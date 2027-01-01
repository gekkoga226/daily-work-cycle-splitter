from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

from .config import Settings
from .gemini import NANOS, estimate_input_tokens, read_prices, token_charge
from .media import Window, render
from .observe import Observation, Span, decode_reply, request_for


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
    rates = read_prices(settings)
    flash_usd_nanos = argon_usd_nanos = flash_calls = argon_calls = 0
    for coarse in coarse_windows(settings, duration):
        first, last = split_frame_range(coarse, coarse.frame_limit, settings.segment_overlap_s)
        may_split = first <= last
        if may_split:
            body = split_request(coarse, coarse.frame_limit, settings)
            flash_calls += 1
            flash_usd_nanos += token_charge(estimate_input_tokens(coarse.frame_limit, body),
                                            settings.segment_flash_output_tokens, rates[settings.flash_model])
        whole = argon_window(coarse.start, coarse.end, duration, settings)
        # Splitting adds at most one overlap and one extra frame due to rounding.
        frames = whole.frame_limit
        count = 2 if may_split else 1
        if may_split:
            frames += math.ceil(settings.segment_overlap_s * whole.fps) + 1
        body = request_for(whole, frames, labels, settings, settings.argon_model)
        text_tokens = estimate_input_tokens(0, body)
        argon_calls += count
        argon_usd_nanos += token_charge(estimate_input_tokens(frames, body) + (count - 1) * text_tokens,
                                        settings.segment_argon_output_tokens * count, rates[settings.argon_model])
    upper_usd = (flash_usd_nanos + argon_usd_nanos) / NANOS
    return {"mode": "segment", "duration_s": duration, "flash_calls": flash_calls,
            "max_argon_calls": argon_calls, "reservation_usd": upper_usd,
            "reservation_jpy": round(upper_usd * settings.jpy_per_usd, 2),
            "budget_usd": min(settings.budget_usd, settings.budget_jpy / settings.jpy_per_usd)}


def merge_pair(left: Span, right: Span, left_window: Window, right_window: Window) -> Span | None:
    if left.label != right.label or left.label == "unknown":
        return None
    if any(a and b and a != b for a, b in ((left.object, right.object), (left.position, right.position))):
        return None
    tolerance = 1 / left_window.fps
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
    candidates = []
    for i, a in enumerate(left):
        if a.end <= rw.start:
            continue
        for j, b in enumerate(right):
            if min(a.end, b.end, lw.end) <= max(a.start, b.start, rw.start):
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


def reconcile(observations: list[Observation]) -> list[Observation]:
    joined = [replace(item, main=item.main.copy(), hands={hand: spans.copy() for hand, spans in item.hands.items()})
              for item in observations]
    for left, right in zip(joined, joined[1:]):
        merge_overlap(left.main, right.main, left.window, right.window)
        for hand in ("left", "right"):
            merge_overlap(left.hands[hand], right.hands[hand], left.window, right.window)
    return joined


def resolve_segment(active, threshold: float, argon_model: str) -> tuple[str, str, str]:
    usable = [(span, owns) for span, observation, owns in active
              if observation.model == argon_model and span.confidence >= threshold]
    spans = [span for span, owns in usable if owns] or [span for span, _ in usable]
    if len({span.label for span in spans}) != 1:
        return "unknown", "", ""
    best = max(spans, key=lambda span: span.confidence)
    return best.label, best.object, best.position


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
                         and abs(a.end - b.start) <= 1 / item.window.fps)
    radius = max(settings.segment_overlap_s / 2, 1 / settings.segment_flash_fps, 1 / settings.segment_argon_fps)
    for split in splits:
        if split.time_s is not None and not any(abs(time - split.time_s) <= radius for time in transitions):
            anomalies.append({"reason": "no_argon_transition_near_flash_split", "time_s": split.time_s,
                              "radius_s": radius, "needs_review": True})
    return anomalies
