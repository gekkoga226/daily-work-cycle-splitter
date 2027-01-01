from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace

from .config import Settings
from .media import Window
from .observe import Observation, Span


@dataclass(frozen=True)
class Candidate:
    time: float
    before: str
    after: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Check:
    start: float
    end: float
    candidates: tuple[Candidate, ...]
    audit: bool = False


def resolve(active, threshold: float, argon_model: str) -> tuple[str, str, str]:
    coarse_by_pass = {}
    zoom = []
    for span, observation, owned in active:
        if observation.zoom:
            zoom.append((span, observation.model))
        else:
            source = observation.window.pass_index
            current = coarse_by_pass.get(source)
            if current is None or owned > current[0]:
                coarse_by_pass[source] = (owned, [span])
            elif owned == current[0]:
                current[1].append(span)
    coarse = [span for _, spans in coarse_by_pass.values() for span in spans]
    usable_zoom = [(span, model) for span, model in zoom if span.confidence >= threshold]
    usable_coarse = [span for span in coarse if span.confidence >= threshold]
    zoom_labels = {span.label for span, _ in usable_zoom}
    coarse_labels = {span.label for span in usable_coarse}
    if len(zoom_labels) == 1 and "unknown" not in zoom_labels:
        label = next(iter(zoom_labels))
        # A detailed view may resolve a disagreement when a coarse view supports
        # it. If all clear coarse views contradict it, leave that interval open.
        if coarse_labels - {"unknown"} and label not in coarse_labels:
            return "unknown", "", ""
        # A lone Argon close-up can corroborate a clear coarse result, but cannot
        # decide a disagreement when the Flash close-up failed or was uncertain.
        if all(model == argon_model for _, model in usable_zoom) and coarse_labels != {label}:
            return "unknown", "", ""
        detailed = [span for span, _ in usable_zoom]
        agreed = [span for span in detailed + usable_coarse if span.label == label]
    elif not zoom and len(coarse_labels) == 1 and "unknown" not in coarse_labels:
        label = next(iter(coarse_labels))
        agreed = usable_coarse
    else:
        return "unknown", "", ""
    return label, *(next(iter(values)) if len(values) == 1 else "" for values in (
        {span.object for span in agreed if span.object}, {span.position for span in agreed if span.position}))


def integrate(observations: list[Observation], duration: float, threshold: float,
              hand: str | None = None, *, argon_model: str = Settings.argon_model, resolve_interval=None) -> list[dict]:
    events = defaultdict(list)
    events[0.0], events[duration] = [], []
    records = []
    for observation in observations:
        window = observation.window
        events[min(duration, max(0.0, window.core_start))]
        events[min(duration, max(0.0, window.core_end))]
        for span in observation.hands[hand] if hand else observation.main:
            if observation.zoom:
                start = max(span.start, window.core_start)
                end = min(span.end, window.core_end)
            else:
                start, end = span.start, span.end
            start, end = max(0.0, start), min(duration, end)
            if start >= end:
                continue
            identifier = len(records)
            records.append((span, observation))
            events[start].append((identifier, True))
            events[end].append((identifier, False))

    active = set()
    points = sorted(events)
    result = []
    for start, end in zip(points, points[1:]):
        for identifier, opens in events[start]:
            if opens:
                active.add(identifier)
            else:
                active.remove(identifier)
        if hand and not active:
            continue
        midpoint = (start + end) / 2
        evidence = [(span, observation, observation.window.core_start <= midpoint < observation.window.core_end)
                    for identifier in sorted(active) for span, observation in [records[identifier]]]
        if resolve_interval is None:
            label, obj, position = resolve(evidence, threshold, argon_model)
        else:
            label, obj, position = resolve_interval(start, end, evidence)
        row = {"start_s": start, "end_s": end, "label": label, "needs_review": label == "unknown"}
        if hand:
            row.update(hand=hand, object=obj, position=position)
        if (result and result[-1]["end_s"] == start
                and all(result[-1][key] == value for key, value in row.items() if key not in {"start_s", "end_s"})):
            result[-1]["end_s"] = end
        else:
            result.append(row)
    return result


def extract_candidates(observations: list[Observation], coarse: list[dict],
                       settings: Settings) -> list[Candidate]:
    by_transition = defaultdict(list)
    for observation in observations:
        window = observation.window
        for a, b in zip(observation.main, observation.main[1:]):
            if a.label == b.label or abs(b.start - a.end) > 1 / window.fps:
                continue
            time = round((a.end + b.start) / 2, 6)
            if not window.core_start <= time < window.core_end:
                continue
            reasons = set()
            if min(a.confidence, b.confidence) < settings.min_confidence or "unknown" in (a.label, b.label):
                reasons.add("low_confidence")
            if min(a.end - a.start, b.end - b.start) < 3 or "rework" in (a.label, b.label):
                reasons.add("short_or_rework")
            by_transition[a.label, b.label].append((time, window.pass_index, reasons))

    passes = {observation.window.pass_index for observation in observations}
    candidates = []
    for (before, after), entries in by_transition.items():
        group = []
        for entry in sorted(entries, key=lambda item: item[0]):
            if group and entry[0] - group[0][0] > 0.5:
                candidates.append(merge_candidate(group, passes, before, after))
                group = []
            group.append(entry)
        if group:
            candidates.append(merge_candidate(group, passes, before, after))

    # Include the sides of a disputed or unobserved span, including chunk seams.
    for a, b in zip(coarse, coarse[1:]):
        time = b["start_s"]
        if not any(abs(candidate.time - time) <= 0.5 for candidate in candidates):
            candidates.append(Candidate(time, a["label"], b["label"], ("coarse_seam",)))
    return sorted(candidates, key=lambda candidate: candidate.time)


def merge_candidate(group, passes, before: str, after: str) -> Candidate:
    times = defaultdict(list)
    reasons = set()
    for time, pass_index, flags in group:
        times[pass_index].append(time)
        reasons.update(flags)
    if times.keys() != passes:
        reasons.add("pass_disagreement")
    centers = [sum(values) / len(values) for values in times.values()]
    return Candidate(round(sum(centers) / len(centers), 6), before, after, tuple(sorted(reasons)))


def check_priority(check: Check) -> tuple[int, int, float]:
    risk = {"low_confidence": 4, "pass_disagreement": 4, "short_or_rework": 2, "coarse_seam": 1}
    return (max((sum(risk[reason] for reason in item.reasons) for item in check.candidates), default=0),
            len(check.candidates), -check.start)


def plan_checks(candidates: list[Candidate], duration: float, settings: Settings) -> list[Check]:
    checks = []
    for candidate in candidates:
        if checks and (candidate.time <= checks[-1].end - .5 or checks[-1].end == duration):
            current = checks[-1]
            checks[-1] = replace(current, candidates=current.candidates + (candidate,))
            continue
        start = round(max(0, min(candidate.time - 5, duration - 10)), 6)
        checks.append(Check(start, min(duration, start + 10), (candidate,)))

    eligible = [Check(float(start), min(duration, start + 10), (), True)
                for start in range(0, math.ceil(duration), 10)
                if not any(start < check.end and check.start < start + 10 for check in checks)]
    count = math.ceil(len(eligible) * settings.audit_fraction)
    audits = [eligible[(2 * index + 1) * len(eligible) // (2 * count)] for index in range(count)]
    if settings.tier == "cheap":
        suspicious = [check for check in checks if check_priority(check)[0] > 0]
        checks = sorted(suspicious, key=check_priority, reverse=True)[:math.ceil(len(checks) * settings.cheap_zoom_fraction)]
    return sorted(checks + audits, key=lambda check: check.start)


def zoom_window(check: Check, duration: float, coarse: list[Observation], settings: Settings) -> Window | None:
    core_start = check.start + (.5 if check.start else 0)
    core_end = check.end - (.5 if check.end < duration else 0)
    if core_start >= core_end:
        return None
    mid = (check.start + check.end) / 2
    available = [observation for observation in coarse if observation.crop
                 and observation.window.start <= mid < observation.window.end]
    available.sort(key=lambda observation: (not observation.window.core_start <= mid < observation.window.core_end,
                                            observation.window.pass_index))
    crop = available[0].crop if available else settings.hand_crop
    return Window(check.start, check.end, core_start, core_end, 10, crop=crop)


def argon_checks(checks: list[Check], flashes: list[Observation], settings: Settings) -> set[int]:
    ranked = []
    for index, (check, observation) in enumerate(zip(checks, flashes)):
        transitions = [(a.label, b.label, (a.end + b.start) / 2)
                       for a, b in zip(observation.main, observation.main[1:])
                       if abs(a.end - b.start) <= 1 / observation.window.fps]
        disagreement = any(not any(a == item.before and b == item.after and abs(time - item.time) <= .5
                                   for a, b, time in transitions) for item in check.candidates)
        low = not observation.main or any(span.confidence < settings.min_confidence or span.label == "unknown"
                                          for span in observation.main)
        if check.candidates and (disagreement or low or check_priority(check)[0]):
            ranked.append(((disagreement, low, check_priority(check)), index))
    limit = math.ceil(sum(bool(check.candidates) for check in checks) * settings.argon_fraction)
    return {index for _, index in sorted(ranked, reverse=True)[:limit]}
