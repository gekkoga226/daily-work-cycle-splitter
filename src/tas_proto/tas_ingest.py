import argparse
import json
import math
import os
import subprocess
from bisect import bisect_left
from datetime import datetime
from fractions import Fraction
from pathlib import Path

from .files import write_json


def probe(path):
    fields = ("stream=codec_name,width,height,time_base,r_frame_rate,avg_frame_rate,"
              "start_pts,duration_ts:stream_tags=creation_time:format_tags=creation_time:"
              "frame=best_effort_timestamp,pkt_duration,duration")
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           fields, "-of", "json", str(path)]
    meta = json.loads(subprocess.check_output(cmd))
    if not meta.get("streams") or not meta.get("frames"):
        raise ValueError(f"No video frames: {path}")
    stream = meta["streams"][0]
    frames = meta["frames"]
    pts = [int(f["best_effort_timestamp"]) for f in frames]
    if any(a >= b for a, b in zip(pts, pts[1:])):
        raise ValueError(f"Non-increasing presentation timestamps: {path}")
    unit = Fraction(stream["time_base"])
    deltas = [b-a for a, b in zip(pts, pts[1:])]
    end = int(stream.get("start_pts", pts[0])) + int(stream.get("duration_ts", 0))
    tail = frames[-1].get("duration") or frames[-1].get("pkt_duration")
    if end <= pts[-1]:
        if not tail or int(tail) <= 0:
            raise ValueError(f"Missing final frame duration: {path}")
        end = pts[-1] + int(tail)
    rate_diff = Fraction(stream["r_frame_rate"]) != Fraction(stream["avg_frame_rate"])
    variable = bool(deltas and max(deltas) - min(deltas) > 1)
    created = (stream.get("tags", {}).get("creation_time") or
               meta.get("format", {}).get("tags", {}).get("creation_time"))
    return {**{k: stream[k] for k in ("codec_name", "width", "height", "time_base",
                                      "r_frame_rate", "avg_frame_rate")},
            "pts": pts, "duration_sec": float((end-pts[0])*unit),
            "creation_time": created, "vfr_warning": rate_diff or variable}


def sample_grid(segment, fps, *, first_step=None, stop_step=None):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    start = segment["start_sec"]
    pts = segment["pts"]
    tick = Fraction(segment["time_base"])
    rate = Fraction(str(fps))
    origin = Fraction(str(start))
    first = math.ceil(start * fps - 1e-9)
    stop = math.ceil((start + segment["duration_sec"]) * fps - 1e-9)
    if first_step is not None:
        first = max(first, first_step)
    if stop_step is not None:
        stop = min(stop, stop_step)
    for step in range(first, stop):
        target = pts[0] + (step / rate - origin) / tick
        i = bisect_left(pts, target)
        if i == len(pts) or (i and target - pts[i-1] <= pts[i] - target):
            i -= 1
        yield [step, i]


def ingest(paths, output, fps):
    if len(paths) == 1 and paths[0].is_dir():
        paths = sorted(p for p in paths[0].iterdir() if p.suffix.lower() == ".mp4")
    if not paths or len(paths) > 32768:
        raise ValueError("Supply 1 to 32768 video parts in recording order")
    if output.resolve() in {p.resolve() for p in paths}:
        raise ValueError("Output would overwrite an input")
    segments, gaps, warnings = [], [], []
    end = 0.0
    previous_time = None
    for i, path in enumerate(paths):
        s = probe(path)
        created = datetime.fromisoformat(s["creation_time"]) if s["creation_time"] else None
        start = end
        if i and created and previous_time:
            delta = (created - previous_time).total_seconds() - segments[-1]["duration_sec"]
            if delta > 0:
                start += delta
                gaps.append({"start_sec": end, "end_sec": start, "before_file_idx": i})
            elif delta < -0.001:
                warnings.append(f"part {i}: creation times overlap; concatenated in input order")
        elif i:
            warnings.append(f"part {i}: unknown recording gap; assumed contiguous")
        if s["vfr_warning"]:
            warnings.append(f"part {i}: variable PTS intervals or unequal reported rates")
        s.update(path=Path(os.path.relpath(path, output.parent)).as_posix(), start_sec=start)
        s["samples"] = list(sample_grid(s, fps))
        segments.append(s)
        end = start + s["duration_sec"]
        previous_time = created
    timeline = dict(schema_version="1.0", fps=fps, duration_sec=end, segments=segments,
                    recording_gap=gaps, warnings=warnings)
    write_json(output, timeline)
    for warning in warnings:
        print(f"warning: {warning}")
    return timeline


def main():
    parser = argparse.ArgumentParser(description="Index split videos in supplied order, or one folder in filename order")
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("timeline.json"))
    parser.add_argument("--fps", type=float, default=2.0)
    args = parser.parse_args()
    ingest(args.inputs, args.output, args.fps)
