"""Compress ordered Phase 1 person rows to one continuous series for a seat."""
import argparse
from collections import Counter, deque
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import schemas
from .files import read_json, staged
from .seat_pose import FEATURE_TYPE, Observation, Regions


def state_schema(regions, fps):
    # Indices are stored separately so arbitrary zone IDs cannot collide with state labels.
    labels = [dict(zone_id=z) for z in regions.active_ids] + [
        dict(occupancy_state="empty"), dict(occupancy_state="occluded")]
    return pa.schema([
        ("timeline_sec", pa.float64()), ("seat_zone_id", pa.string()),
        ("primary_track_id", pa.int32()), ("occupancy_state", pa.string()),
        ("worker_handover", pa.bool_()), ("sub_workers_count", pa.int32()),
        ("active_zone_id", pa.string()), ("zone_onehot", pa.list_(pa.float32(), len(labels))),
        ("wrist_track_id", pa.int32()), ("wrist_xy", pa.list_(pa.float32())),
        ("pose_features", FEATURE_TYPE), ("valid_pose_ratio", pa.float32()),
        ("pose_missing", pa.bool_()), ("recording_gap", pa.bool_()),
    ], metadata={"tas.zone_order": json.dumps(labels), "tas.fps": str(fps), "tas.version": "1.0",
                 "tas.camera_id": regions.camera_id})


class Seat:
    def __init__(self, regions, fps):
        self.regions = regions
        self.fps = fps
        self.primary = None
        self.last_seen = None
        self.departed = None
        self.starts = {}
        self.previous_features = None
        self.history = deque()
        self.counts = Counter()

    def zone_average(self, step, label):
        self.history.append((step, label))
        self.counts[label] += 1
        while step - self.history[0][0] >= 2 * self.fps:
            _, old = self.history.popleft()
            self.counts[old] -= 1
        return [self.counts[i] / len(self.history) for i in range(len(self.regions.active_ids) + 2)]

    def update(self, step, people, gap):
        sec = step / self.fps
        seat_id = self.regions.seat["zone_id"]
        old = self.primary
        current = people.get(old)
        self.starts = {i: self.starts.get(i, step) for i, p in people.items()
                       if p.usable and p.zone == seat_id}
        candidates = [i for i, start in self.starts.items()
                      if step - start >= self.regions.seat["min_dwell_sec"] * self.fps - 1e-9]
        visible = current is not None and current.usable
        ambiguous = (visible and current.zone in self.regions.active_ids and
                     any(current.overlaps(p) for i, p in people.items() if i != old))
        keep = visible and current.zone in self.regions.active_ids and not ambiguous
        # Reserve a missing incumbent for five seconds, including when a helper remains.
        if visible and current.zone not in self.regions.active_ids:
            self.departed = (old, step)
        confirmed_exit = self.departed is not None and self.departed[0] == old
        awaiting_arrival = confirmed_exit and bool(self.starts) and not candidates
        reserve = (old is not None and not keep
                   and ((not visible and not confirmed_exit) or ambiguous or awaiting_arrival)
                   and step - self.last_seen <= 5 * self.fps + 1e-9)
        if not keep and not reserve:
            def rank(i):
                p = people[i]
                distance = math.dist(p.anchor, self.regions.center)
                return (self.starts[i], distance, -p.facing(), i)

            self.primary = min(candidates, key=rank, default=None)
            if self.primary is not None:
                chosen = people[self.primary]
                ambiguous = any(chosen.overlaps(p) for i, p in people.items() if i != self.primary)
                if ambiguous:
                    self.primary = None
        p = people.get(self.primary)
        predecessor = old
        if self.departed and step - self.departed[1] <= 5 * self.fps:
            predecessor = self.departed[0]
        changed = predecessor is not None and self.primary is not None and predecessor != self.primary
        if self.primary is not None and not reserve:
            self.departed = None
        active = features = ratio = None
        state = "empty"
        if reserve or gap:
            state = "occluded"
            if p is not None and not awaiting_arrival:
                ratio = p.valid.mean()
        elif p is not None:
            state = "handover" if changed else "occupied"
            self.last_seen = step
            active = p.zone
            ratio = p.valid.mean()
            features = p.features(self.previous_features if old == self.primary else None, 1 / self.fps)
            if all(value is None for value in features.values()):
                features = None
        elif ambiguous or any(not p.usable and p.zone == seat_id for p in people.values()):
            state = "occluded"
        self.previous_features = features
        label = len(self.regions.active_ids) + int(state == "occluded")
        if active is not None:
            label = self.regions.active_ids.index(active)
        helpers = sum(i != self.primary for i in candidates)
        if state == "occluded" and self.primary is None:
            helpers = None
        # Keep a unique pending observation identifiable during dwell. The reader
        # only uses it if the same uninterrupted track subsequently claims the seat.
        wrist_id = self.primary if active is not None else None
        if state == "empty" and len(people) == 1 and len(self.starts) == 1:
            wrist_id = next(iter(self.starts))
        wrist_xy = None
        if wrist_id is not None:
            obs = people[wrist_id]
            coords = obs.xy[9:11] / self.regions.resolution[1]
            wrist_xy = np.where(obs.valid[9:11, None], coords, np.nan).ravel().tolist()
        return dict(timeline_sec=sec, seat_zone_id=seat_id, primary_track_id=self.primary,
                    wrist_track_id=wrist_id, wrist_xy=wrist_xy,
                    occupancy_state=state, worker_handover=changed, active_zone_id=active,
                    sub_workers_count=helpers,
                    zone_onehot=self.zone_average(step, label), pose_features=features,
                    valid_pose_ratio=ratio, pose_missing=features is None, recording_gap=gap)


def input_grid(source, timeline_path, fps):
    meta = source.schema_arrow.metadata or {}
    grid = json.loads(meta[b"tas.grid"]) if b"tas.grid" in meta else {}
    spans = grid.get("spans")
    if timeline_path:
        doc = read_json(timeline_path)
        schemas.timeline(doc)
        indexed = [[s["start_sec"], s["start_sec"] + s["duration_sec"]] for s in doc["segments"]]
        if spans is not None and spans != indexed:
            raise ValueError("Pose extent disagrees with timeline")
        spans = indexed
        fps = fps if fps is not None else grid.get("fps", doc["fps"])
    if fps is None:
        fps = grid.get("fps", 2.)
    if not schemas.positive(fps) or ("fps" in grid and grid["fps"] != fps):
        raise ValueError("Invalid fps or disagreement with extraction fps")
    if spans is not None:
        end = 0.
        for start, stop in spans:
            if not (schemas.number(start) and schemas.number(stop) and end <= start < stop):
                raise ValueError("Invalid recording span")
            end = stop
        if not spans or spans[0][0] != 0:
            raise ValueError("Invalid recording extent")
    return fps, spans


def observations(source, fps, regions):
    def rows():
        for batch in source.iter_batches(batch_size=1024, columns=[
                "timeline_sec", "track_id", "bbox_xyxy", "keypoints"]):
            yield from batch.to_pylist()

    prior = -1
    for sec, group in groupby(rows(), key=lambda r: r["timeline_sec"]):
        tick = sec * fps
        step = round(tick)
        if abs(tick - step) > 1e-6 or step <= prior:
            raise ValueError("Expected ordered times on the extraction grid; check --fps")
        frame = {}
        for row in group:
            i = row["track_id"]
            if i is None or i in frame:
                raise ValueError("Invalid or duplicate track_id at a sampling time")
            frame[i] = Observation.from_row(row, regions)
        yield step, frame
        prior = step


def state_rows(source, fps, spans, regions):
    frames = observations(source, fps, regions)
    pending = next(frames, None)
    seat = Seat(regions, fps)
    step = segment = 0
    prior_gap = False
    stop = math.ceil(spans[-1][1] * fps - 1e-9) if spans else None
    while (step < stop if stop is not None else pending is not None):
        gap = False
        if spans:
            while segment + 1 < len(spans) and step >= math.ceil(spans[segment][1] * fps - 1e-9):
                segment += 1
                if spans[segment][0] > spans[segment-1][1]:
                    seat = Seat(regions, fps)
            gap = step < math.ceil(spans[segment][0] * fps - 1e-9)
            if gap != prior_gap:
                seat = Seat(regions, fps)
            prior_gap = gap
        frame = {}
        if pending and pending[0] == step:
            if gap:
                raise ValueError("Pose row in recording gap")
            frame = pending[1]
            pending = next(frames, None)
        yield seat.update(step, frame, gap)
        step += 1
    if pending:
        raise ValueError("Pose row outside recording extent")


def build_states(tracks, zones, output, *, fps=None, timeline=None, seat_id=None):
    if output.resolve() in {p.resolve() for p in (tracks, zones, timeline) if p}:
        raise ValueError("Output would overwrite an input")
    doc = read_json(zones)
    schemas.zones(doc)
    regions = Regions(doc, seat_id)
    with pq.ParquetFile(tracks) as source:
        if source.schema_arrow != schemas.TRACKS:
            raise ValueError("Expected Phase 1 tracks_pose schema")
        fps, spans = input_grid(source, timeline, fps)
        schema = state_schema(regions, fps)
        count = 0
        buffer = []
        with staged(output) as temp, pq.ParquetWriter(temp, schema, compression="zstd") as writer:
            for row in state_rows(source, fps, spans, regions):
                buffer.append(row)
                count += 1
                if len(buffer) == 1024:
                    writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                    buffer.clear()
            if buffer:
                writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracks", type=Path)
    parser.add_argument("zones", type=Path)
    parser.add_argument("--output", type=Path, default=Path("seat_states.parquet"))
    parser.add_argument("--timeline", type=Path, help="Supply the recorded extent for legacy pose files")
    parser.add_argument("--fps", type=float, help="Sampling rate for legacy files (default: timeline fps or 2)")
    parser.add_argument("--seat-zone-id", help="Target workstation (required when several are configured)")
    args = parser.parse_args()
    count = build_states(args.tracks, args.zones, args.output, fps=args.fps,
                         timeline=args.timeline, seat_id=args.seat_zone_id)
    print(f"{count} seat states, {args.output.stat().st_size} bytes")


if __name__ == "__main__":
    main()
