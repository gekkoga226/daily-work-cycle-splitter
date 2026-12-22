"""Match a cycle or reviewed template bank against one seat-state recording."""
import argparse
import math
import os
from pathlib import Path

import numpy as np

from . import schemas
from .cycle_paths import anchor_cost, dtw_paths, landmark_paths, margin, mark_specs
from .files import read_json, write_json
from .match_signal import load_signal
from .wrist_match import wrist_paths, wrist_profile


def relative(path, base):
    return Path(os.path.relpath(path, base)).as_posix()


def templates(path):
    doc = read_json(path)
    if "templates" in doc:
        schemas.version(doc)
        entries = doc["templates"]
    else:
        entries = [doc]
    seen = set()
    for item in entries:
        schemas.template(item)
        key = item["template_id"]
        if key in seen or item.get("label", "positive") not in ("positive", "negative"):
            raise ValueError("Invalid template id or label in bank")
        seen.add(key)
    if not any(t.get("label", "positive") == "positive" for t in entries):
        raise ValueError("At least one positive template is required")
    return entries


def reference_path(item, definition, target):
    if "states_path" in item:
        return definition.parent / item["states_path"]
    if target.parent.name == item["source_video_run"]:
        return target
    return definition.parent / item["source_video_run"] / "seat_states.parquet"


def interval_fields(start, end):
    start, end = float(start), float(end)
    def hms(sec):
        tenths = round(sec*10)
        return f"{tenths//36000:02}:{tenths//600%60:02}:{tenths//10%60:02}.{tenths%10}"
    return dict(start_sec=round(start, 6), end_sec=round(end, 6), start_hms=hms(start),
                end_hms=hms(end), duration_sec=round(end-start, 6))


def iou(a, b):
    overlap = max(0., min(a["end_sec"], b["end_sec"])-max(a["start_sec"], b["start_sec"]))
    return overlap / (a["duration_sec"] + b["duration_sec"] - overlap)


def nms(rows):
    kept = []
    for row in sorted(rows, key=lambda c: (-c["confidence"], c["start_sec"], c["template_id"])):
        if all(iou(row, prev) < .3 for prev in kept):
            kept.append(row)
    return sorted(kept, key=lambda c: c["start_sec"])


def match_segment(template, ref, lo, hi, full):
    sig = full.seconds()
    x = ref.x[lo:hi]
    specs = mark_specs(template, ref, lo, hi)
    short = template["duration_sec"] < 900
    if short:
        specs = [specs[0], specs[-1]]
    costs = [anchor_cost(ref.x, sig.x, at, offsets) for _,at,offsets in specs]
    start_cost, end_cost = costs[0], costs[-1]
    bounds = np.asarray(template["duration_bounds_ratio"]) * template["duration_sec"]
    paths = (dtw_paths(x, sig.x, start_cost, end_cost, bounds) if short else
             landmark_paths(specs, costs, bounds))
    times = np.r_[sig.times, full.times[-1]+1/full.fps]
    for start, end, similarity, path, dist in paths:
        a, b = times[start], times[end]
        if not bounds[0]-1e-6 <= b-a <= bounds[1]+1e-6:
            continue
        part = full.interval(a, b)
        quality = float(np.mean(part.quality))
        if quality < .15:
            continue
        m1, m2 = margin(start_cost, start), margin(end_cost, end)
        typical = math.exp(-abs(math.log((b-a)/template["duration_sec"])))
        score = .55*similarity + .25*(m1+m2)/2 + .10*typical + .10*quality
        yield dict(**interval_fields(a,b), template_id=template["template_id"],
                   confidence=round(float(np.clip(score, 0, 1)), 6), boundary_refined=False,
                   start_margin_score=round(m1, 6), end_margin_score=round(m2, 6),
                   flags=["worker_handover"] if part.handover.any() else [],
                   evidence=dict(method="subsequence_dtw" if short else "landmark_dp",
                                 matched_landmarks=None if short else len(path),
                                 total_landmarks=None if short else len(specs),
                                 dtw_distance_norm=dist, pose_quality=round(quality, 6),
                                 occluded_ratio=round(float(np.mean(~np.isfinite(part.x[:,0]))), 6),
                                 path=[dict(id=key, offset_sec=float(offset),
                                            timeline_sec=float(times[p])) for key,offset,p in path]))


def match_wrists(item, profile, segment):
    _, _, baseline, active = profile
    rms = np.zeros(2)
    rms[active] = np.sqrt(np.nanmean(baseline, axis=0))
    times = np.r_[segment.times, segment.times[-1]+1/segment.fps]
    for start, end, fit, margins in wrist_paths(profile, segment, item["duration_sec"],
                                               item["duration_bounds_ratio"]):
        part = segment.take(slice(start, end))
        quality = float(np.mean(part.quality))
        if quality < .15:
            continue
        yield dict(**interval_fields(times[start], times[end]), template_id=item["template_id"],
                   confidence=round(float(fit), 6), boundary_refined=False,
                   start_margin_score=round(float(margins[0]), 6),
                   end_margin_score=round(float(margins[1]), 6),
                   flags=["worker_handover"] if part.handover.any() else [],
                   evidence=dict(method="wrist_trajectory", wrist_rms=rms.tolist(),
                                 matched_landmarks=None, total_landmarks=None, dtw_distance_norm=None,
                                 pose_quality=round(quality, 6),
                                 occluded_ratio=round(float(np.mean(~np.isfinite(part.x[:,0]))), 6),
                                 path=[]))


def match(states, definition, output, run_id=None):
    entries = templates(definition)
    seat = entries[0]["target_seat_zone_id"]
    zones = {}
    target = load_signal(states, seat, zones)
    if len(target.times) == 0 or target.fps < 1:
        raise ValueError("Target seat absent or sampling rate below 1 fps")
    # Split on the original grid: even a gap shorter than one second breaks a path.
    edges = np.flatnonzero(np.diff(np.r_[False, ~target.gap, False])).reshape(-1, 2)
    positive, negative = [], []
    sources = {states.resolve(): target}
    for item in entries:
        if item["target_seat_zone_id"] != seat:
            raise ValueError("A bank must describe a single seat")
        source = reference_path(item, definition, states).resolve()
        if output.resolve() in {source, states.resolve(), definition.resolve()}:
            raise ValueError("Output would overwrite an input")
        if source not in sources:
            sources[source] = load_signal(source, seat, zones)
        original = sources[source]
        a, b = item["start_sec"], item["end_sec"]
        if (len(original.times) == 0 or original.fps < 1 or a < original.times[0]-1e-6
                or b > original.times[-1]+1/original.fps+1e-6 or original.interval(a,b).gap.any()):
            raise ValueError("Template outside recorded seat interval")
        ref = original.seconds()
        lo, hi = ref.times.searchsorted([a-1e-8, b-1e-8])
        if hi-lo < 4 or not original.interval(a,b).quality.any():
            raise ValueError("Template has insufficient observations")
        out = negative if item.get("label") == "negative" else positive
        profile = None
        if (item["duration_sec"] < 900 and original.camera == target.camera
                and target.wrists is not None and not item["landmarks"]):
            profile = wrist_profile(original.interval(a, b))
        for left, right in edges:
            segment = target.take(slice(left,right))
            if segment.times[-1]+1/target.fps-segment.times[0] >= item["duration_bounds_ratio"][0]*(b-a):
                if profile is None:
                    out.extend(match_segment(item, ref, lo, hi, segment))
                else:
                    out.extend(match_wrists(item, profile, segment))
    for row in positive:
        competing = max((c["confidence"] for c in negative if iou(row,c) >= .5), default=0)
        if competing:
            row["confidence"] = round(float(np.clip(row["confidence"] +
                .3*(row["confidence"]-competing)-.12, 0, 1)), 6)
            row["flags"].append("negative_overlap")
    kept = nms([row for row in positive if row["confidence"] >= .5])
    for i,row in enumerate(kept, 1):
        row.update(cycle_id=f"CYC-{i:03}", triage_level="auto_ok" if row["confidence"] >= .8 else "review")
    doc = dict(schema_version="1.0", stage="coarse", run_id=run_id or states.parent.resolve().name,
               seat_zone_id=seat, states_path=relative(states, output.parent),
               template_path=relative(definition, output.parent), candidates=kept)
    schemas.candidates(doc)
    write_json(output, doc, indent=2)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path)
    p.add_argument("template", type=Path)
    p.add_argument("--run-id")
    p.add_argument("--output", type=Path, default=Path("candidates_coarse.json"))
    args = p.parse_args()
    doc = match(args.states, args.template, args.output, args.run_id)
    print(f"{len(doc['candidates'])} candidates")


if __name__ == "__main__":
    main()

