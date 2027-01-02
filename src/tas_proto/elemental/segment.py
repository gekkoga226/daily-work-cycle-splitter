from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from operator import itemgetter
from pathlib import Path

from .config import Settings
from .gemini import (call_reservation_nanos, estimate_input_tokens, read_prices,
                     summarize_send_order, token_charge)
from .media import Window, render
from .observe import Observation, Span, decode_reply, request_for
from .timeline import integrate


# Observation timestamps are rounded to six decimal places. Two rounded
# endpoints can differ by one extra microsecond, plus floating-point error.
TIMESTAMP_TOLERANCE_S = 1e-6 + 1e-9


@dataclass(frozen=True)
class Split:
    window: Window
    time_s: float | None
    finish_reason: str


def coarse_windows(settings: Settings, duration: float) -> list[Window]:
    max_core = settings.segment_max_s - settings.segment_overlap_s
    count = math.ceil(duration / max_core) if duration > settings.segment_max_s else 1
    cuts = [round(i * duration / count, 6) for i in range(count)] + [duration]
    return [Window(start, end, start, end, settings.segment_flash_fps)
            for start, end in zip(cuts, cuts[1:])]


def argon_window(start: float, end: float, duration: float, settings: Settings) -> Window:
    padding = settings.segment_overlap_s / 2
    return Window(round(max(0, start - padding), 6), round(min(duration, end + padding), 6),
                  start, end, settings.segment_argon_fps)


def argon_windows(splits: list[Split], duration: float, settings: Settings) -> list[Window]:
    windows = []
    for split in splits:
        cuts = [split.window.start]
        if split.time_s is not None:
            cuts.append(split.time_s)
        cuts.append(split.window.end)
        windows.extend(argon_window(start, end, duration, settings) for start, end in zip(cuts, cuts[1:]))
    return windows


def split_frame_range(window: Window, count: int, overlap: float) -> tuple[int, int]:
    margin = max((window.end - window.start) / 4, overlap / 2)
    return (max(1, math.ceil(round(margin * window.fps, 8))),
            min(count - 1, math.floor(round((window.end - window.start - margin) * window.fps, 8))))


def split_request(window: Window, count: int, settings: Settings) -> dict:
    first, last = split_frame_range(window, count, settings.segment_overlap_s)
    choice = (f"Choose one frame number between {first} and {last}, inclusive, at a visible change "
              "in the broad work phase. Prefer a change near the center of that range. "
              if first <= last else "There is no eligible frame, so return -1. ")
    return {
        "prompt": (f"Use the overlaid frame numbers 0 through {count - 1} in this silent overview. "
                   f"{choice}Return -1 if no eligible change is visible. Do not name or segment individual tasks."),
        "video": {"videoMetadata": {"fps": window.fps}},
        "generation": {
            "candidateCount": 1,
            "maxOutputTokens": settings.segment_flash_output_tokens,
            "mediaResolution": f"MEDIA_RESOLUTION_{settings.coarse_resolution}",
            "thinkingConfig": {"thinkingLevel": settings.flash_coarse_thinking},
            "responseMimeType": "application/json",
            "responseSchema": {"type": "OBJECT", "properties": {"splitFrame": {"type": "INTEGER"}},
                               "required": ["splitFrame"]},
        },
    }


def propose_split(video: Path, source: str, window: Window, settings: Settings, cache: Path,
                  gemini) -> Split:
    clip, count = render(video, source, window, cache, bound_size=True)
    first, last = split_frame_range(window, count, settings.segment_overlap_s)
    if first > last:
        return Split(window, None, "NO_ELIGIBLE_FRAME")
    body = split_request(window, count, settings)
    reason, result = decode_reply(gemini.call(settings.flash_model, body, clip, count))
    if reason != "STOP":
        return Split(window, None, reason)
    frame = result.get("splitFrame")
    if type(frame) is not int or (frame != -1 and not first <= frame <= last):
        return Split(window, None, "INVALID_SPLIT")
    return Split(window, round(window.start + frame / window.fps, 6) if frame != -1 else None, reason)


def segment_plan(settings: Settings, duration: float, labels: dict[str, str]) -> dict:
    rates = read_prices(settings, standard_floor=True)
    flash_reserve = call_reservation_nanos(
        settings.flash_model, settings.segment_flash_output_tokens, rates[settings.flash_model],
    )
    argon_reserve = call_reservation_nanos(
        settings.argon_model, settings.segment_argon_output_tokens, rates[settings.argon_model],
    )
    flash_steps: list[tuple[str, str, int, int, int]] = []
    argon_steps: list[tuple[str, str, int, int, int]] = []
    for coarse in coarse_windows(settings, duration):
        first, last = split_frame_range(coarse, coarse.frame_limit, settings.segment_overlap_s)
        may_split = first <= last
        if may_split:
            body = split_request(coarse, coarse.frame_limit, settings)
            flash_est = token_charge(estimate_input_tokens(coarse.frame_limit, body),
                                     settings.segment_flash_output_tokens, rates[settings.flash_model])
            flash_steps.append(("flash_splits", settings.flash_model, settings.segment_flash_output_tokens,
                                flash_est, flash_reserve))
        whole = argon_window(coarse.start, coarse.end, duration, settings)
        # Splitting adds at most one overlap and one extra frame due to rounding.
        frames = whole.frame_limit
        if may_split:
            frames += math.ceil(settings.segment_overlap_s * whole.fps) + 1
            first_half = math.ceil(frames / 2)
            call_frames = (first_half, frames - first_half)
        else:
            call_frames = (frames,)
        for count in call_frames:
            body = request_for(whole, count, labels, settings, settings.argon_model)
            argon_est = token_charge(estimate_input_tokens(count, body),
                                     settings.segment_argon_output_tokens, rates[settings.argon_model])
            argon_steps.append(("argon_segments", settings.argon_model, settings.segment_argon_output_tokens,
                                argon_est, argon_reserve))
    return {
        "mode": "segment",
        "duration_s": duration,
        "flash_calls": len(flash_steps),
        "max_argon_calls": len(argon_steps),
        "segment_include_hands": settings.segment_include_hands,
        "output_token_limits": {
            "flash": settings.segment_flash_output_tokens,
            "argon": settings.segment_argon_output_tokens,
        },
        **summarize_send_order(flash_steps + argon_steps, settings),
    }


def merge_pair(left: Span, right: Span, left_window: Window, right_window: Window) -> Span | None:
    if left.label != right.label or left.label == "unknown":
        return None
    if any(a and b and a != b for a, b in ((left.object, right.object), (left.position, right.position))):
        return None
    tolerance = 1 / left_window.fps + TIMESTAMP_TOLERANCE_S
    starts_late = right.start == right_window.start and left.start <= right.start
    ends_early = left.end == left_window.end and right.end >= left.end
    if ((not starts_late and abs(left.start - right.start) > tolerance)
            or (not ends_early and abs(left.end - right.end) > tolerance)):
        return None
    best = right if right.confidence > left.confidence else left
    return replace(best, start=left.start if starts_late else best.start,
                   end=right.end if ends_early else best.end)


def merge_overlap(left: list[Span], right: list[Span], lw: Window, rw: Window) -> None:
    if lw.end <= rw.start:
        return

    def isolated(spans, index, window):
        span = spans[index]
        frame = 1 / window.fps + TIMESTAMP_TOLERANCE_S
        return ((index == 0 or spans[index - 1].end < span.start - frame)
                and (index + 1 == len(spans) or spans[index + 1].start > span.end + frame))

    candidates = []
    for i, a in enumerate(left):
        if a.end <= rw.start or not isolated(left, i, lw):
            continue
        for j, b in enumerate(right):
            if (min(a.end, b.end, lw.end) <= max(a.start, b.start, rw.start)
                    or not isolated(right, j, rw)):
                continue
            merged = merge_pair(a, b, lw, rw)
            if merged:
                distance = abs(a.start - b.start) + abs(a.end - b.end)
                candidates.append((distance, i, j, merged))
    used_left, used_right = set(), set()
    for _, i, j, merged in sorted(candidates):
        if i not in used_left and j not in used_right:
            used_left.add(i)
            used_right.add(j)
            left[i] = replace(merged, start=max(merged.start, lw.start), end=min(merged.end, lw.end))
            right[j] = replace(merged, start=max(merged.start, rw.start), end=min(merged.end, rw.end))


def visible_transition(a: Span, b: Span, threshold: float) -> bool:
    return (a.end == b.start and a.label != b.label and "unknown" not in (a.label, b.label)
            and min(a.confidence, b.confidence) >= threshold)


def transitions_in_overlap(spans: list[Span], start: float, end: float, threshold: float) -> dict:
    transitions = defaultdict(list)
    for index, (a, b) in enumerate(zip(spans, spans[1:])):
        if start <= a.end <= end and visible_transition(a, b, threshold):
            transitions[a.label, b.label].append((index, a.end, min(a.confidence, b.confidence)))
    return transitions


def reconcile_transitions(left: list[Span], right: list[Span], lw: Window, rw: Window, threshold: float) -> None:
    start, end = rw.start, lw.end
    if start >= end:
        return
    first = transitions_in_overlap(left, start, end, threshold)
    second = transitions_in_overlap(right, start, end, threshold)
    tolerance = max(1 / lw.fps, 1 / rw.fps) + TIMESTAMP_TOLERANCE_S

    def nearby(transitions, time):
        lo = bisect_left(transitions, time - tolerance, key=itemgetter(1))
        hi = bisect_right(transitions, time + tolerance, key=itemgetter(1))
        return transitions[lo:hi]

    pairs = []
    for labels in first.keys() & second.keys():
        for a in first[labels]:
            matches = nearby(second[labels], a[1])
            if len(matches) == 1 and len(nearby(first[labels], matches[0][1])) == 1:
                pairs.append((a, matches[0]))
    pairs.sort()
    for index, ((i, a_time, a_conf), (j, b_time, b_conf)) in enumerate(pairs):
        if a_time == b_time:
            continue
        if ((index > 0 and pairs[index - 1][1][0] >= j)
                or (index + 1 < len(pairs) and pairs[index + 1][1][0] <= j)):
            continue
        time = b_time if b_conf > a_conf else a_time
        if max(left[i].start, right[j].start) < time < min(left[i + 1].end, right[j + 1].end):
            left[i:i + 2] = [replace(left[i], end=time), replace(left[i + 1], start=time)]
            right[j:j + 2] = [replace(right[j], end=time), replace(right[j + 1], start=time)]


def reconcile(observations: list[Observation], threshold: float) -> list[Observation]:
    joined = [replace(item, main=item.main.copy(), hands={hand: spans.copy() for hand, spans in item.hands.items()})
              for item in observations]
    for left, right in zip(joined, joined[1:]):
        reconcile_transitions(left.main, right.main, left.window, right.window, threshold)
        for hand in ("left", "right"):
            reconcile_transitions(left.hands[hand], right.hands[hand], left.window, right.window, threshold)
            merge_overlap(left.hands[hand], right.hands[hand], left.window, right.window)
    return joined


def integrate_segment(observations: list[Observation], duration: float, settings: Settings,
                      hand: str | None = None) -> tuple[list[dict], list[dict]]:
    threshold = settings.min_confidence
    disagreements = []
    agreement = []

    def resolve_interval(start, end, active):
        usable = [(span, item, owns) for span, item, owns in active
                  if item.model == settings.argon_model and span.confidence >= threshold]
        known = [(span, item) for span, item, _ in usable if span.label != "unknown"]
        labels = {span.label for span, _ in known}
        if len({id(item) for _, item in known}) > 1:
            if len(labels) > 1:
                if disagreements and disagreements[-1][1] == start:
                    disagreements[-1] = (disagreements[-1][0], end)
                else:
                    disagreements.append((start, end))
                return "unknown", "", ""
            agreement.append((start, end))
        spans = [span for span, _, owns in usable if owns] or [span for span, _, _ in usable]
        if len({span.label for span in spans}) != 1:
            return "unknown", "", ""
        best = max(spans, key=lambda span: span.confidence)
        return best.label, best.object, best.position

    rows = integrate(observations, duration, threshold, hand, resolve_interval=resolve_interval)
    anomalies = [{"reason": "argon_transition_disagreement", "start_s": start, "end_s": end, "needs_review": True}
                 for start, end in disagreements]
    argon = [item for item in observations if item.model == settings.argon_model]
    unsupported = list(unsupported_handoffs(rows, argon, agreement, threshold, hand))
    anomalies.extend({"reason": "unsupported_merged_transition", "start_s": start, "end_s": end,
                      "time_s": time, "needs_review": True} for start, time, end in unsupported)
    if hand:
        for item in anomalies:
            item["hand"] = hand
    return mark_unknown(rows, [(start, end) for start, _, end in unsupported]), anomalies


def unsupported_handoffs(rows, observations, agreement, threshold, hand):
    changes = [(before, after) for before, after in zip(rows, rows[1:])
               if before["end_s"] == after["start_s"] and before["label"] != after["label"]
               and "unknown" not in (before["label"], after["label"])]
    observed = set()
    for item in observations:
        spans = item.hands[hand] if hand else item.main
        observed.update((a.end, a.label, b.label) for a, b in zip(spans, spans[1:])
                        if visible_transition(a, b, threshold))

    handoffs = {}
    for left, right in zip(observations, observations[1:]):
        lw, rw = left.window, right.window
        if lw.core_end != rw.core_start:
            continue
        # The selected view can switch anywhere in the overlap if one view
        # lacks usable evidence, even when the planned cut is elsewhere.
        cut = lw.core_end
        first = bisect_left(changes, rw.start, key=lambda pair: pair[0]["end_s"])
        last = bisect_right(changes, lw.end, key=lambda pair: pair[0]["end_s"])
        for before, after in changes[first:last]:
            time = before["end_s"]
            if (time, before["label"], after["label"]) in observed:
                continue
            lo, hi = rw.start, lw.end
            if time == cut:
                lo, hi = min(lo, cut - 1 / lw.fps), max(hi, cut + 1 / rw.fps)
            prior_lo, prior_hi = handoffs.get(time, (lo, hi))
            handoffs[time] = min(lo, prior_lo), max(hi, prior_hi)

    for before, after in changes:
        time = before["end_s"]
        if time not in handoffs:
            continue
        lo, hi = handoffs[time]
        # Agreement on either side of a handoff remains usable even when the
        # combined change itself is missing from every individual observation.
        left = bisect_right(agreement, time, key=itemgetter(1))
        right = bisect_left(agreement, time, key=itemgetter(0))
        start = max(lo, before["start_s"], agreement[left - 1][1] if left else lo)
        end = min(hi, after["end_s"], agreement[right][0] if right < len(agreement) else hi)
        yield start, time, end


def mark_unknown(rows: list[dict], intervals: list[tuple[float, float]]) -> list[dict]:
    if not intervals:
        return rows
    unknowns = []
    for start, end in sorted(intervals):
        if unknowns and start <= unknowns[-1][1]:
            unknowns[-1] = (unknowns[-1][0], max(unknowns[-1][1], end))
        else:
            unknowns.append((start, end))
    remaining = iter(unknowns)
    interval = next(remaining, None)
    checked = []

    def append(start, end, row, unknown=False):
        if start >= end:
            return
        item = {**row, "start_s": start, "end_s": end}
        if unknown:
            item.update(label="unknown", needs_review=True)
            if "hand" in item:
                item.update(object="", position="")
        if (checked and checked[-1]["end_s"] == start
                and all(checked[-1][key] == value for key, value in item.items() if key not in {"start_s", "end_s"})):
            checked[-1]["end_s"] = end
        else:
            checked.append(item)

    for row in rows:
        start, end = row["start_s"], row["end_s"]
        while interval is not None and interval[0] < end:
            lo, hi = interval
            append(start, min(lo, end), row)
            append(max(start, lo), min(hi, end), row, unknown=True)
            start = max(start, hi)
            if hi > end:
                break
            interval = next(remaining, None)
        append(start, end, row)
    return checked


def segment_anomalies(splits: list[Split], observations: list[Observation], settings: Settings) -> list[dict]:
    anomalies = [{"reason": "flash_split_unavailable", "start_s": split.window.start,
                  "end_s": split.window.end, "finish_reason": split.finish_reason, "needs_review": True}
                 for split in splits if split.finish_reason not in {"STOP", "NO_ELIGIBLE_FRAME"}]
    anomalies.extend({"reason": "argon_response_unavailable", "start_s": item.window.core_start,
                      "end_s": item.window.core_end, "finish_reason": item.finish_reason, "needs_review": True}
                     for item in observations if item.finish_reason != "STOP")
    transitions = sorted((a.end + b.start) / 2 for item in observations for a, b in zip(item.main, item.main[1:])
                         if a.label != b.label and "unknown" not in (a.label, b.label)
                         and min(a.confidence, b.confidence) >= settings.min_confidence
                         and abs(a.end - b.start) <= 1 / item.window.fps + TIMESTAMP_TOLERANCE_S)
    radius = max(settings.segment_overlap_s / 2, 1 / settings.segment_flash_fps, 1 / settings.segment_argon_fps)
    for split in splits:
        if split.time_s is not None and not any(abs(time - split.time_s) <= radius for time in transitions):
            anomalies.append({"reason": "no_argon_transition_near_flash_split", "time_s": split.time_s,
                              "radius_s": radius, "needs_review": True})
    return anomalies
