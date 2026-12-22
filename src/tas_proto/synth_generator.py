"""Generate reproducible Phase 1 pose rows and independent cycle/event times."""
import argparse
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import schemas
from .files import staged, write_json

EVENTS = ("crossing", "helper", "handover", "occlusion", "interruption", "speed")
FPS = 2


def zone_config():
    def rect(name, role, x1, x2, y1, y2, dwell):
        return dict(zone_id=name, role=role, name=name, priority=1, min_dwell_sec=dwell,
                    polygon_norm=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    return dict(schema_version="1.0", camera_id="synthetic", reference_resolution=[1280, 720],
                anchor_point_rule="hip_or_ankle_midpoint", zones=[
                    rect("bench", "workstation", .30, .70, .50, .96, 2.),
                    rect("shelf", "parts_shelf", .04, .29, .50, .96, 1.),
                    rect("output", "output_area", .71, .97, .50, .96, 1.),
                    rect("aisle", "aisle", 0., 1., 0., .49, 0.)])


# COCO-17, local offsets from the ankle midpoint in normalized image space.
BODY = np.array([(0,-.33),(-.01,-.34),(.01,-.34),(-.02,-.33),(.02,-.33),
                 (-.044,-.27),(.044,-.27),(-.058,-.19),(.058,-.19),
                 (-.04,-.13),(.04,-.13),(-.033,-.15),(.033,-.15),
                 (-.035,-.08),(.035,-.08),(-.04,0),(.04,0)])


def person(step, ident, x, y, phase, rng):
    xy = BODY + [x, y]
    wave = math.sin(phase)
    xy[[7, 9], 0] += [.014 * wave, .035 * wave]
    xy[[8, 10], 0] -= [.012 * wave, .028 * wave]
    xy[[9, 10], 1] -= [.09 * (1 + wave), .08 * (1 + math.cos(phase))]
    xy += rng.normal(0, .0006, xy.shape)
    pose = np.column_stack((xy, rng.uniform(.85, .99, 17)))
    box = np.r_[xy.min(axis=0) - .01, xy.max(axis=0) + .01]
    return dict(timeline_sec=step/FPS, track_id=ident, frame_idx=step, source_file_idx=0,
                bbox_xyxy=box.tolist(), det_score=.95, keypoints=pose.tolist())


def schedule(minutes, events):
    nominal = minutes * 60
    slow, fast = (.7, 1.5) if "speed" in events else (1., 1.)
    midpoint = nominal / (2 * slow)
    pause = 12. if "interruption" in events else 0.
    duration = midpoint + pause + nominal / (2 * fast)
    # Quantize cycle boundaries to a tenth of a second, independently of the sample grid.
    return slow, fast, midpoint, pause, round(duration, 1)


def event_windows(duration, midpoint, pause, events):
    windows = {}
    for name, fraction, length in [("crossing", .12, 4.), ("helper", .24, 8.),
                                   ("handover", .36, 4.), ("occlusion", .80, 5.)]:
        if name in events:
            start = math.floor(duration * fraction)
            windows[name] = (start, start + length)
    if pause:
        windows["interruption"] = (midpoint, midpoint + pause)
    return windows


def generate(directory, minutes=5, cycles=1, events=(), seed=20261221):
    if not schemas.positive(minutes) or type(cycles) is not int or cycles < 1:
        raise ValueError("Cycle length and count must be positive")
    if set(events) - set(EVENTS):
        raise ValueError("Unknown synthetic event")
    slow, fast, midpoint, pause, duration = schedule(minutes, events)
    windows = event_windows(duration, midpoint, pause, events)
    truth = dict(seed=seed, fps=FPS, nominal_minutes=minutes, rates=[slow, fast], cycles=[])
    rng = np.random.default_rng(seed)
    directory = Path(directory)
    total = round(cycles * duration, 1)
    schema = schemas.indexed_tracks(FPS, [[0., total]])
    buffer = []
    with staged(directory / "tracks_pose.parquet") as tmp, pq.ParquetWriter(
            tmp, schema, **schemas.PARQUET_OPTIONS) as writer:
        for cycle in range(cycles):
            start, end = round(cycle * duration, 1), round((cycle + 1) * duration, 1)
            truth["cycles"].append(dict(start_sec=start, end_sec=end, events={
                k: [round(start+a, 1), round(start+b, 1)] for k, (a,b) in windows.items()}))
            for step in range(math.ceil(start * FPS), math.ceil(end * FPS)):
                t = step/FPS - start
                active = {k for k, (a,b) in windows.items() if a <= t < b}
                if "occlusion" in active:
                    continue
                progress = min(t, midpoint) * slow + max(0., t - midpoint - pause) * fast
                fraction = progress / (minutes * 60)
                x = .50
                if .06 <= fraction < .10:
                    x = .17
                elif .91 <= fraction < .96:
                    x = .82
                phase = progress * 2 * math.pi / (7. if x == .50 else 3.)
                ident = 1
                if "handover" in windows:
                    ident += cycle + int(t >= windows["handover"][1])
                buffer.append(person(step, ident, x, .84, phase, rng))
                if "crossing" in active:
                    dt = t - windows["crossing"][0]
                    # Three seconds in the aisle, then one second at the workstation edge.
                    buffer.append(person(step, cycles+2, .10 + .16 * dt, .45 if dt < 3 else .76, t, rng))
                if "helper" in active:
                    buffer.append(person(step, cycles+3, .64, .84, t, rng))
                if "handover" in active:
                    buffer.append(person(step, ident+1, .63, .84, phase, rng))
                if "handover" in windows and 0 <= t - windows["handover"][1] < 1:
                    # The departing track is still visible in the aisle.
                    buffer.append(person(step, ident-1, .43, .45, t, rng))
                if len(buffer) >= 1024:
                    writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                    buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
    write_json(directory / "zones.json", zone_config(), indent=2)
    write_json(directory / "truth.json", truth, indent=2)
    return truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minutes", type=int, choices=[5, 30, 120], default=5)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--events", nargs="*", choices=EVENTS, default=[])
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()
    generate(args.directory, args.minutes, args.cycles, args.events, args.seed)


if __name__ == "__main__":
    main()
