"""Refine coarse cycle boundaries using 5–10 fps video or indexed fine states."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import schemas
from .boundary_video import VideoWindows
from .cycle_paths import SCALES
from .files import read_json, staged, write_json
from .match_signal import distance, load_signal, profile_cost
from .tas_extract import Models
from .tas_match import interval_fields, reference_path, relative, templates


class FineStates:
    def __init__(self, path, seat, labels, fps):
        self.path, self.seat, self.labels = path, seat, labels
        with pq.ParquetFile(path) as source:
            if float(source.schema_arrow.metadata[b"tas.fps"]) != fps:
                raise ValueError("Fine states must be sampled at the specified 5–10 fps")

    def window(self, start, end):
        return load_signal(self.path, self.seat, self.labels, (start, end))


def wrist_vectors(signal, rms):
    # Use the same camera plane and template excursion scale at both rates.
    active = rms > 0
    xy = signal.wrists[:, active] / (2*rms[active, None])
    return np.column_stack((np.full(len(xy), np.nan), xy.reshape(len(xy), -1)))


def fit_edge(ref, target, reference_time, coarse, radius, side, *, wrist_rms=None, duration=None):
    if min(len(ref.times), len(target.times)) < 3 or not ref.quality.any():
        return None
    fps = target.fps
    center = int(ref.times.searchsorted(reference_time-1e-7))
    # Use up to 5 s on each side; center is the first sample of the new state.
    width = round(5*fps)
    ref_x, target_x = ref.x, target.x
    if wrist_rms is not None:
        if ref.wrists is None or target.wrists is None or ref.camera != target.camera:
            return None
        ref_x = wrist_vectors(ref, wrist_rms)
        target_x = wrist_vectors(target, wrist_rms)
        width = min(width, max(1, round(duration*fps/2)))
    offsets = np.arange(-width, width+1)
    # Outside the cycle there may be an unrelated task. Use only local context there.
    offsets = offsets[offsets >= -fps] if side == "start" else offsets[offsets <= fps]
    if wrist_rms is not None:
        offsets = offsets[offsets >= 0] if side == "start" else offsets[offsets < 0]
    valid = (center+offsets >= 0) & (center+offsets < len(ref.times))
    offsets = offsets[valid]
    if len(offsets) < 3 or ref.gap[center+offsets].any():
        return None
    times = np.r_[target.times, target.times[-1]+1/fps]
    positions = np.flatnonzero(abs(times-coarse) <= radius+1e-7)
    if not len(positions):
        return None
    costs = profile_cost(ref_x, target_x, center, offsets, positions, SCALES)
    if wrist_rms is None and 0 < center < len(ref_x) and distance(ref_x[center-1], ref_x[center]) > .16:
        edge = profile_cost(ref_x, target_x, center, np.array([-1,0]), positions, np.ones(1))
        ok = np.isfinite(edge)
        costs[ok] = .55*costs[ok] + .45*edge[ok]
    origin = target.times.searchsorted(coarse-1e-7)
    for i, k in enumerate(positions):
        low, high = sorted((origin, k))
        if target.gap[max(0,low-1):high+1].any() or not target.quality[max(0,k-width):k+width].any():
            costs[i] = np.inf
    good = np.isfinite(costs)
    if not good.any():
        return None
    best = np.min(costs)
    if best > .32 or (good.sum() > 1 and np.ptp(costs[good]) < 1e-6):
        return None
    # For equal fits prefer the coarse boundary; file edges get no special reward.
    choices = np.flatnonzero(costs <= best+1e-8)
    chosen = choices[np.argmin(abs(times[positions[choices]]-coarse))]
    return float(times[positions[chosen]]), round(float(np.clip(1-best, 0, 1)), 6)


def refine(coarse_path, output, csv_path, *, fine_states=None, timeline=None, zones=None,
           models_dir=Path("models"), fps=10, radius=12):
    if not 5 <= fps <= 10 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Specify 5–10 fps and a positive search radius")
    if (fine_states is None) == (timeline is None) or (timeline is not None and zones is None):
        raise ValueError("Supply --fine-states, or --timeline with --zones")
    doc = read_json(coarse_path)
    schemas.candidates(doc)
    if doc["stage"] != "coarse":
        raise ValueError("Expected coarse candidates")
    seat = doc["seat_zone_id"]
    definition = coarse_path.parent / doc["template_path"]
    states = coarse_path.parent / doc["states_path"]
    entries = {t["template_id"]: t for t in templates(definition)}
    labels, sources, anchors = {}, {}, {}
    protected = {p.resolve() for p in (coarse_path, definition, states, fine_states, timeline, zones) if p}
    models = None

    def source(item=None):
        nonlocal models
        path, index, config = fine_states, timeline, zones
        if item is not None:
            coarse_ref = reference_path(item, definition, states)
            same = coarse_ref.resolve() == states.resolve()
            protected.add(coarse_ref.resolve())
            if fine_states and ("fine_states_path" in item or not same):
                path = (definition.parent / item["fine_states_path"] if "fine_states_path" in item
                        else coarse_ref.with_name("seat_states_fine.parquet"))
            if timeline and ("timeline_path" in item or not same):
                index = (definition.parent/item["timeline_path"] if "timeline_path" in item
                         else coarse_ref.with_name("timeline.json"))
            if timeline and ("zones_path" in item or not same):
                config = (definition.parent/item["zones_path"] if "zones_path" in item
                          else coarse_ref.with_name("zones.json"))
        key = tuple(p.resolve() for p in (path,index,config) if p)
        protected.update(key)
        if key not in sources:
            if path:
                sources[key] = FineStates(path, seat, labels, fps)
            else:
                if models is None:
                    models = Models(models_dir)
                video = VideoWindows(index, config, seat, fps, labels, models)
                protected.update((index.parent/s["path"]).resolve() for s in video.doc["segments"])
                sources[key] = video
        return sources[key]

    for row in doc["candidates"]:
        item = entries[row["template_id"]]
        original = (row["start_sec"], row["end_sec"])
        fitted, scores = [], []
        rms = row["evidence"].get("wrist_rms")
        search = radius if rms is None else min(radius, row["duration_sec"]/4)
        for side, t in zip(("start","end"), original):
            key = (row["template_id"], side)
            at = item[side+"_sec"]
            if key not in anchors:
                anchors[key] = source(item).window(at-5.1, at+5.1)
            target = source().window(t-search-5.1, t+search+5.1)
            fit = fit_edge(anchors[key], target, at, t, search, side,
                           wrist_rms=None if rms is None else np.asarray(rms), duration=item["duration_sec"])
            if fit is not None and not fine_states:
                fit = (min(fit[0], source().duration), fit[1])
            fitted.append(t if fit is None else fit[0])
            scores.append(None if fit is None else fit[1])
        low, high = np.asarray(item["duration_bounds_ratio"])*item["duration_sec"]
        if not low-1e-6 <= fitted[1]-fitted[0] <= high+1e-6:
            fitted, scores = original, [None,None]
        row.update(interval_fields(*fitted), coarse_start_sec=original[0], coarse_end_sec=original[1],
                   boundary_refined=all(s is not None for s in scores))
        for side, score in zip(("start","end"), scores):
            if score is None:
                row["flags"].append(side+"_unresolved")
            else:
                row[side+"_margin_score"] = score
    doc.update(stage="refined", states_path=relative(states,output.parent),
               template_path=relative(definition,output.parent))
    schemas.candidates(doc)
    if output.resolve() == csv_path.resolve() or protected & {output.resolve(),csv_path.resolve()}:
        raise ValueError("Output would overwrite an input or another output")
    columns = ["cycle_id","template_id","start_sec","end_sec","duration_sec","start_hms","end_hms",
               "confidence","triage_level","coarse_start_sec","coarse_end_sec","boundary_refined",
               "start_margin_score","end_margin_score","flags"]
    with staged(csv_path) as tmp:
        with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in doc["candidates"]:
                writer.writerow({**row, "flags":json.dumps(row["flags"])})
    write_json(output, doc, indent=2)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("coarse", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--timeline", type=Path)
    group.add_argument("--fine-states", type=Path)
    p.add_argument("--zones", type=Path)
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--fps", type=int, choices=range(5,11), default=10)
    p.add_argument("--radius", type=float, default=12)
    p.add_argument("--output", type=Path, default=Path("candidates.json"))
    p.add_argument("--csv", type=Path, help="Default: next to output with .csv suffix")
    args = p.parse_args()
    doc = refine(args.coarse, args.output, args.csv or args.output.with_suffix(".csv"),
                 fine_states=args.fine_states, timeline=args.timeline, zones=args.zones,
                 models_dir=args.models_dir, fps=args.fps, radius=args.radius)
    print(f"{len(doc['candidates'])} candidates processed")


if __name__ == "__main__":
    main()

