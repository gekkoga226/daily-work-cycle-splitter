"""Validation of version 1.0 interchange formats."""
import math
import json
from fractions import Fraction

import pyarrow as pa

from .tas_ingest import sample_grid

TRACKS = pa.schema([
    ("timeline_sec", pa.float64()), ("source_file_idx", pa.int16()),
    ("frame_idx", pa.int32()), ("track_id", pa.int32()),
    ("bbox_xyxy", pa.list_(pa.float32(), 4)), ("det_score", pa.float32()),
    ("keypoints", pa.list_(pa.list_(pa.float32(), 3), 17)),
])
PARQUET_OPTIONS = dict(compression="zstd", compression_level=6,
                       use_dictionary=False, use_byte_stream_split=True)


def indexed_tracks(fps, spans):
    """Retain the sampled extent, including spans that contain no person rows."""
    grid = json.dumps({"fps": fps, "spans": spans}, allow_nan=False)
    return TRACKS.with_metadata({b"tas.grid": grid.encode()})


def require(condition, field):
    if not condition:
        raise ValueError(f"Invalid {field}")


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def positive(v):
    return number(v) and v > 0


def text(v):
    return isinstance(v, str) and bool(v.strip())


def version(doc):
    require(doc["schema_version"] == "1.0", "schema_version")


def zones(doc):
    version(doc)
    require(text(doc["camera_id"]), "camera_id")
    res = doc["reference_resolution"]
    require(len(res) == 2 and all(type(v) is int and v > 0 for v in res), "resolution")
    require(doc["anchor_point_rule"] == "hip_or_ankle_midpoint", "anchor rule")
    regions = doc["zones"]
    require(isinstance(regions, list) and regions and
            len({r["zone_id"] for r in regions}) == len(regions), "zone ids")
    for region in regions:
        require(all(text(region[k]) for k in ("zone_id", "name", "role")), "zone labels")
        require(type(region["priority"]) is int, "priority")
        require(number(region["min_dwell_sec"]) and region["min_dwell_sec"] >= 0, "dwell")
        poly = region["polygon_norm"]
        require(len(poly) >= 3 and all(len(p) == 2 and
                all(number(v) and 0 <= v <= 1 for v in p) for p in poly), "polygon_norm")
        area2 = sum(a[0]*b[1] - a[1]*b[0] for a, b in zip(poly, poly[1:]+poly[:1]))
        require(abs(area2) > 0 and len(set(map(tuple, poly))) == len(poly), "polygon area")


def template(doc):
    version(doc)
    require(all(text(doc[k]) for k in ("template_id", "target_seat_zone_id", "source_video_run")), "template ids")
    start, end, duration = (doc[k] for k in ("start_sec", "end_sec", "duration_sec"))
    require(all(number(t) for t in (start, end, duration)) and 0 <= start < end
            and math.isclose(duration, end-start, abs_tol=1e-6), "duration")
    bounds = doc["duration_bounds_ratio"]
    require(len(bounds) == 2 and all(positive(n) for n in bounds) and bounds[0] <= bounds[1], "bounds")
    boundary = doc["boundary_definition"]
    for side in ("start", "end"):
        require(text(boundary[side + "_event_text"]), "event text")
        refs = boundary[side + "_ref_images"]
        require(isinstance(refs, list) and len(refs) == 3 and all(map(text, refs)), "boundary references")
    landmarks = doc["landmarks"]
    require(isinstance(landmarks, list) and len({m["id"] for m in landmarks}) == len(landmarks), "landmarks")
    for m in landmarks:
        require(text(m["id"]) and text(m["role"]) and positive(m["window_sec"]) and
                number(m["offset_sec"]) and 0 <= m["offset_sec"] <= duration, "landmark")
    require(isinstance(doc["negative_examples"], list), "negative_examples")


def timeline(doc):
    version(doc)
    require(positive(doc["fps"]), "fps")
    require(isinstance(doc["segments"], list) and 0 < len(doc["segments"]) <= 32768, "segments")
    end = 0.
    gaps = []
    for i, s in enumerate(doc["segments"]):
        require(text(s["path"]) and text(s["codec_name"]), "source")
        require(all(type(s[k]) is int and s[k] > 0 for k in ("width", "height")), "resolution")
        require(type(s["vfr_warning"]) is bool and
                all(Fraction(s[k]) >= 0 for k in ("avg_frame_rate", "r_frame_rate")), "frame rates")
        require(s["creation_time"] is None or text(s["creation_time"]), "creation time")
        pts = s["pts"]
        require(pts and all(type(p) is int for p in pts) and all(a < b for a,b in zip(pts, pts[1:])), "pts")
        tick = Fraction(s["time_base"])
        require(tick > 0 and positive(s["duration_sec"]) and
                (pts[-1]-pts[0])*tick < s["duration_sec"], "duration_sec")
        require(number(s["start_sec"]) and s["start_sec"] >= end and (i or s["start_sec"] == 0), "segment start")
        if s["start_sec"] > end:
            gaps.append(dict(start_sec=end, end_sec=s["start_sec"], before_file_idx=i))
        require(s["samples"] == list(sample_grid(s, doc["fps"])), "sample mapping")
        end = s["start_sec"] + s["duration_sec"]
    require(doc["recording_gap"] == gaps and doc["duration_sec"] == end, "timeline extent")
    require(isinstance(doc["warnings"], list) and all(map(text, doc["warnings"])), "warnings")


def candidates(doc):
    version(doc)
    require(doc["stage"] in ("coarse", "refined"), "stage")
    require(all(text(doc[k]) for k in ("run_id", "seat_zone_id", "states_path", "template_path")),
            "candidate metadata")
    rows = doc["candidates"]
    require(isinstance(rows, list) and len({r["cycle_id"] for r in rows}) == len(rows), "candidates")
    for r in rows:
        require(all(text(r[k]) for k in ("cycle_id", "template_id", "start_hms", "end_hms")), "candidate ids")
        start, end, dur = r["start_sec"], r["end_sec"], r["duration_sec"]
        require(all(number(v) for v in (start, end, dur)) and 0 <= start < end
                and math.isclose(dur, end - start, abs_tol=1e-5), "candidate interval")
        require(number(r["confidence"]) and 0 <= r["confidence"] <= 1, "confidence")
        require(r["triage_level"] in ("auto_ok", "review"), "triage_level")
        require(type(r["boundary_refined"]) is bool, "boundary_refined")
        for key in ("start_margin_score", "end_margin_score"):
            require(number(r[key]) and 0 <= r[key] <= 1, key)
        require(isinstance(r["flags"], list) and all(map(text, r["flags"])), "flags")
        if doc["stage"] == "refined":
            cs, ce = r["coarse_start_sec"], r["coarse_end_sec"]
            require(number(cs) and number(ce) and 0 <= cs < ce, "coarse interval")
        ev = r["evidence"]
        require(isinstance(ev, dict) and ev["method"] in
                ("subsequence_dtw", "landmark_dp", "wrist_trajectory"), "evidence.method")
        if ev["method"] == "wrist_trajectory":
            rms = ev.get("wrist_rms")
            require(isinstance(rms, list) and len(rms) == 2 and
                    all(number(v) and v >= 0 for v in rms) and any(rms), "wrist_rms")
            require(all(ev[k] is None for k in ("matched_landmarks", "total_landmarks",
                                                 "dtw_distance_norm")), "wrist evidence")
        elif ev["method"] == "subsequence_dtw":
            require(ev["matched_landmarks"] is None and ev["total_landmarks"] is None, "dtw landmarks")
            require(number(ev["dtw_distance_norm"]) and ev["dtw_distance_norm"] >= 0, "dtw_distance_norm")
        else:
            require(type(ev["matched_landmarks"]) is int and type(ev["total_landmarks"]) is int
                    and 0 < ev["matched_landmarks"] <= ev["total_landmarks"], "landmark counts")
            require(ev["dtw_distance_norm"] is None, "landmark dtw_distance_norm")
        require(number(ev["pose_quality"]) and 0 <= ev["pose_quality"] <= 1, "pose_quality")
        require(number(ev["occluded_ratio"]) and 0 <= ev["occluded_ratio"] <= 1, "occluded_ratio")
        path = ev["path"]
        require(isinstance(path, list) and all(
            isinstance(p, dict) and text(p["id"]) and number(p["offset_sec"]) and number(p["timeline_sec"])
            for p in path), "evidence.path")
