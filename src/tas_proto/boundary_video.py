"""PTS-indexed decoding and seat reconstruction in a local time window."""
from fractions import Fraction
from itertools import groupby
import math

import av
import pyarrow as pa

from . import schemas
from .files import read_json
from .match_signal import from_table
from .seat_pose import Observation, Regions
from .tas_extract import frame_rows
from .tas_ingest import sample_grid
from .tas_state import Seat, state_schema
from .tracking import Tracker


def window_frames(path, segment, samples):
    groups = groupby(samples, key=lambda pair: pair[1])
    target, steps = next(groups, (None, None))
    if target is None:
        return
    pts = segment["pts"]
    tick = Fraction(segment["time_base"])
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(int(pts[target]*tick/stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("Decoded frame has no PTS")
            actual = frame.pts * frame.time_base
            if actual < pts[target]*tick:
                continue
            if actual != pts[target]*tick or (frame.width, frame.height) != (segment["width"], segment["height"]):
                raise ValueError(f"Video disagrees with timeline near frame {target}")
            yield target, list(steps), frame.to_ndarray(format="bgr24")
            target, steps = next(groups, (None, None))
            if target is None:
                return
    raise ValueError(f"Short window decode: {path}")


class VideoWindows:
    def __init__(self, timeline, zones_path, seat_id, fps, labels, models):
        self.doc = read_json(timeline)
        schemas.timeline(self.doc)
        zones = read_json(zones_path)
        schemas.zones(zones)
        self.regions = Regions(zones, seat_id)
        self.directory = timeline.parent
        self.duration = self.doc["duration_sec"]
        self.labels, self.models, self.fps = labels, models, fps

    def window(self, start, end):
        fps = self.fps
        warmup = max(5., self.regions.seat["min_dwell_sec"]+2)
        first = max(0, math.ceil((start-warmup)*fps-1e-8))
        stop = math.ceil(min(self.duration, end)*fps-1e-8)
        tracker, seat = Tracker(), Seat(self.regions, fps)
        rows = []
        at = first
        for part, seg in enumerate(self.doc["segments"]):
            samples = sample_grid(seg, fps, first_step=first, stop_step=stop)
            if seg["start_sec"] >= end or seg["start_sec"]+seg["duration_sec"] <= first/fps:
                continue
            for idx, steps, frame in window_frames(self.directory/seg["path"], seg, samples):
                if steps[0][0] > at:
                    tracker, seat = Tracker(), Seat(self.regions, fps)
                    rows.extend(seat.update(step, {}, True) for step in range(at, steps[0][0]))
                    seat = Seat(self.regions, fps)
                observations = {}
                for row in frame_rows(self.models, tracker, frame, steps, idx, part, seg, fps):
                    step = round(row["timeline_sec"]*fps)
                    observations.setdefault(step, {})[row["track_id"]] = Observation.from_row(row, self.regions)
                for step, _ in steps:
                    rows.append(seat.update(step, observations.get(step, {}), False))
                    at = step+1
        if at < stop:
            seat = Seat(self.regions, fps)
            rows.extend(seat.update(step, {}, True) for step in range(at,stop))
        table = pa.Table.from_pylist(rows, schema=state_schema(self.regions, fps))
        return from_table(table, self.labels, fps).interval(start,end)

