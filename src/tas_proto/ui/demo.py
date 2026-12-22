"""Generate a self-contained synthetic demo project so all 5 UI screens work out of the box."""
import csv
import json
import math
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .. import schemas
from ..files import staged, write_json
from ..seat_pose import Regions
from ..tas_ingest import ingest
from ..tas_match import interval_fields
from ..tas_state import state_schema

DEMO_PROJECT_ID = "demo_line_a"
DEMO_DURATION_SEC = 76.0
DEMO_FPS = 10
DEMO_WIDTH = 960
DEMO_HEIGHT = 540

# Ground-truth synthetic cycles (seconds): 4 cycles of ~12-14s with realistic speed variation
DEMO_TRUTH_CYCLES = [
    ("GT-001", 6.0, 19.2),
    ("GT-002", 24.5, 37.0),
    ("GT-003", 43.0, 56.8),
    ("GT-004", 60.5, 72.8),
]


def _demo_zones_doc():
    return {
        "schema_version": "1.0",
        "camera_id": "cam_demo_line_a",
        "reference_resolution": [DEMO_WIDTH, DEMO_HEIGHT],
        "anchor_point_rule": "hip_or_ankle_midpoint",
        "zones": [
            {
                "zone_id": "bench",
                "name": "主作業台 A1",
                "role": "workstation",
                "priority": 1,
                "min_dwell_sec": 2.0,
                "polygon_norm": [[0.28, 0.42], [0.68, 0.42], [0.68, 0.88], [0.28, 0.88]],
            },
            {
                "zone_id": "shelf",
                "name": "部品供給棚",
                "role": "shelf",
                "priority": 2,
                "min_dwell_sec": 0.5,
                "polygon_norm": [[0.04, 0.34], [0.24, 0.34], [0.24, 0.84], [0.04, 0.84]],
            },
            {
                "zone_id": "output",
                "name": "完成品トレイ",
                "role": "output",
                "priority": 2,
                "min_dwell_sec": 0.5,
                "polygon_norm": [[0.72, 0.38], [0.94, 0.38], [0.94, 0.84], [0.72, 0.84]],
            },
            {
                "zone_id": "aisle",
                "name": "背面通路",
                "role": "aisle",
                "priority": 3,
                "min_dwell_sec": 0.0,
                "polygon_norm": [[0.04, 0.10], [0.94, 0.10], [0.94, 0.30], [0.04, 0.30]],
            },
        ],
    }


def _worker_state_at(t):
    """Return (phase_label, x_norm, y_norm, arm_lift, active_zone, handover) at time t."""
    for idx, (_, start, end) in enumerate(DEMO_TRUTH_CYCLES):
        if start <= t <= end:
            p = (t - start) / (end - start)
            handover = idx == 1 and 0.45 <= p <= 0.58
            if p < 0.18:
                # Reaching shelf for part
                frac = p / 0.18
                x = 0.48 - 0.32 * math.sin(frac * math.pi * 0.5)
                y = 0.62 - 0.06 * frac
                return ("PICK", x, y, 0.8, "shelf", handover)
            if p < 0.78:
                # Assembling at main bench
                local = (p - 0.18) / 0.60
                x = 0.44 + 0.08 * math.sin(local * math.pi * 3.0)
                y = 0.64 + 0.03 * math.cos(local * math.pi * 2.0)
                return ("ASSEMBLE", x, y, 0.3 + 0.4 * abs(math.sin(local * math.pi * 4.0)), "bench", handover)
            # Placing finished piece on output tray
            frac = (p - 0.78) / 0.22
            x = 0.48 + 0.33 * math.sin(frac * math.pi * 0.5)
            y = 0.62 - 0.04 * frac
            return ("PLACE", x, y, 0.7, "output", handover)
    # Idle / waiting at bench
    return ("IDLE", 0.48 + 0.02 * math.sin(t * 0.5), 0.72, 0.05, "bench", False)


def _render_frame(t):
    """Draw a clean synthetic factory workstation frame (BGR uint8)."""
    frame = np.full((DEMO_HEIGHT, DEMO_WIDTH, 3), (38, 41, 44), dtype=np.uint8)

    # Subtle floor grid
    for gx in range(0, DEMO_WIDTH, 60):
        cv2.line(frame, (gx, 0), (gx, DEMO_HEIGHT), (46, 50, 54), 1)
    for gy in range(0, DEMO_HEIGHT, 60):
        cv2.line(frame, (0, gy), (DEMO_WIDTH, gy), (46, 50, 54), 1)

    # Background aisle lane
    cv2.rectangle(frame, (38, 54), (902, 162), (52, 56, 60), -1)
    cv2.rectangle(frame, (38, 54), (902, 162), (82, 88, 94), 1)
    cv2.putText(frame, "AISLE", (52, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (145, 152, 158), 1, cv2.LINE_AA)

    # Parts shelf (left)
    cv2.rectangle(frame, (38, 184), (230, 454), (58, 72, 72), -1)
    cv2.rectangle(frame, (38, 184), (230, 454), (105, 148, 145), 2)
    for sy in (240, 310, 380):
        cv2.line(frame, (50, sy), (218, sy), (90, 120, 118), 2)
    cv2.putText(frame, "PARTS SHELF", (52, 212), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (186, 215, 212), 1, cv2.LINE_AA)

    # Main assembly bench (center)
    cv2.rectangle(frame, (268, 226), (652, 475), (62, 65, 68), -1)
    cv2.rectangle(frame, (268, 226), (652, 475), (120, 128, 134), 2)
    cv2.rectangle(frame, (350, 260), (570, 340), (78, 84, 88), -1)
    cv2.putText(frame, "WORKSTATION A1", (284, 252), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (210, 216, 220), 1, cv2.LINE_AA)

    # Output tray (right)
    cv2.rectangle(frame, (691, 205), (902, 454), (66, 62, 54), -1)
    cv2.rectangle(frame, (691, 205), (902, 454), (165, 145, 112), 2)
    cv2.putText(frame, "OUTPUT TRAY", (706, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (218, 204, 178), 1, cv2.LINE_AA)

    phase, x_norm, y_norm, arm_lift, active_zone, handover = _worker_state_at(t)
    cx = int(x_norm * DEMO_WIDTH)
    cy = int(y_norm * DEMO_HEIGHT)

    # Worker shadow & body
    cv2.ellipse(frame, (cx, cy + 56), (34, 12), 0, 0, 360, (24, 26, 28), -1)
    torso_color = (56, 116, 198) if phase != "IDLE" else (105, 112, 118)
    # Legs
    cv2.line(frame, (cx - 12, cy + 16), (cx - 16, cy + 54), (72, 82, 92), 7, cv2.LINE_AA)
    cv2.line(frame, (cx + 12, cy + 16), (cx + 16, cy + 54), (72, 82, 92), 7, cv2.LINE_AA)
    # Torso
    cv2.rectangle(frame, (cx - 22, cy - 32), (cx + 22, cy + 18), torso_color, -1)
    # Head + helmet
    cv2.circle(frame, (cx, cy - 48), 16, (210, 196, 182), -1)
    cv2.ellipse(frame, (cx, cy - 53), (17, 11), 0, 180, 360, (230, 195, 60), -1)
    # Arms responding to phase & arm_lift
    arm_reach = int(42 + 26 * arm_lift)
    arm_y = int(cy - 18 - 28 * arm_lift)
    if phase == "PICK":
        cv2.line(frame, (cx - 20, cy - 22), (cx - arm_reach, arm_y), (205, 195, 185), 6, cv2.LINE_AA)
        cv2.line(frame, (cx + 20, cy - 22), (cx + 24, cy + 4), (205, 195, 185), 6, cv2.LINE_AA)
        cv2.rectangle(frame, (cx - arm_reach - 10, arm_y - 8), (cx - arm_reach + 6, arm_y + 8), (42, 150, 224), -1)
    elif phase == "PLACE":
        cv2.line(frame, (cx - 20, cy - 22), (cx - 24, cy + 4), (205, 195, 185), 6, cv2.LINE_AA)
        cv2.line(frame, (cx + 20, cy - 22), (cx + arm_reach, arm_y), (205, 195, 185), 6, cv2.LINE_AA)
        cv2.rectangle(frame, (cx + arm_reach - 6, arm_y - 8), (cx + arm_reach + 10, arm_y + 8), (58, 178, 110), -1)
    else:
        cv2.line(frame, (cx - 20, cy - 22), (cx - 32, arm_y + 10), (205, 195, 185), 6, cv2.LINE_AA)
        cv2.line(frame, (cx + 20, cy - 22), (cx + 32, arm_y + 10), (205, 195, 185), 6, cv2.LINE_AA)
        if phase == "ASSEMBLE":
            cv2.rectangle(frame, (cx - 12, arm_y + 2), (cx + 12, arm_y + 18), (42, 150, 224), -1)

    if handover:
        # Second worker briefly overlapping during handover
        hx, hy = cx + 56, cy - 16
        cv2.rectangle(frame, (hx - 18, hy - 26), (hx + 18, hy + 16), (138, 108, 72), -1)
        cv2.circle(frame, (hx, hy - 40), 14, (205, 192, 180), -1)
        cv2.putText(frame, "HANDOVER", (hx - 34, hy - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 200, 255), 1, cv2.LINE_AA)

    # Top-left HUD strip (clean technical timestamp + phase)
    cv2.rectangle(frame, (0, 0), (DEMO_WIDTH, 34), (20, 23, 26), -1)
    mins = int(t // 60)
    secs = t % 60
    hud = f"CAM_DEMO_LINE_A   {mins:02d}:{secs:05.2f}   STATE:{phase:<8s}   ZONE:{active_zone.upper()}"
    cv2.putText(frame, hud, (16, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (232, 236, 238), 1, cv2.LINE_AA)

    # Phase status indicator dot (green active, muted gray idle)
    dot_color = (72, 184, 116) if phase != "IDLE" else (112, 118, 124)
    cv2.circle(frame, (DEMO_WIDTH - 24, 17), 6, dot_color, -1)
    return frame


def _write_demo_video(path):
    """Write a fast, seekable H.264 MP4 with frequent keyframes (GOP=10 -> 1s)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with staged(path) as tmp:
        with av.open(str(tmp), mode="w", format="mp4", options={"movflags": "faststart"}) as container:
            stream = container.add_stream("libx264", rate=DEMO_FPS)
            stream.cctx.width = DEMO_WIDTH
            stream.cctx.height = DEMO_HEIGHT
            stream.cctx.pix_fmt = "yuv420p"
            stream.cctx.options = {"preset": "ultrafast", "crf": "28", "g": str(DEMO_FPS)}
            total_frames = int(DEMO_DURATION_SEC * DEMO_FPS)
            for idx in range(total_frames):
                bgr = _render_frame(idx / DEMO_FPS)
                av_frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
                av_frame.pts = idx
                for packet in stream.encode(av_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)


def _write_demo_states(path, zones_doc):
    """Write a schema-valid 2 fps seat_states.parquet matching the demo video."""
    fps = 2.0
    regions = Regions(zones_doc, "bench")
    schema = state_schema(regions, fps)
    n = int(DEMO_DURATION_SEC * fps)
    times = np.arange(n, dtype=np.float64) / fps
    active_ids = regions.active_ids
    zone_names = []
    handovers = []
    onehots = []
    feat_rows = {field.name: [] for field in schema.field("pose_features").type}

    for i, t in enumerate(times):
        phase, x_norm, y_norm, arm_lift, active_zone, handover = _worker_state_at(float(t))
        zone_names.append(active_zone)
        handovers.append(bool(handover))
        oh = [0.0] * (len(active_ids) + 2)
        oh[active_ids.index(active_zone)] = 1.0
        onehots.append(oh)
        level = 0.8 if phase == "PICK" else (-0.6 if phase == "PLACE" else (0.3 if phase == "ASSEMBLE" else -1.5))
        for k, field in enumerate(schema.field("pose_features").type):
            val = float(level * (0.6 + 0.05 * k) + 0.08 * math.sin(float(t) * 0.6 + k))
            if pa.types.is_boolean(field.type):
                feat_rows[field.name].append(arm_lift > 0.5)
            elif "speed" in field.name:
                feat_rows[field.name].append(abs(val))
            else:
                feat_rows[field.name].append(val)

    feat_arrays = [pa.array(feat_rows[f.name], type=f.type) for f in schema.field("pose_features").type]
    pose_struct = pa.StructArray.from_arrays(feat_arrays, names=[f.name for f in schema.field("pose_features").type])
    data = {
        "timeline_sec": pa.array(times, type=pa.float64()),
        "seat_zone_id": pa.array(["bench"] * n, type=pa.string()),
        "primary_track_id": pa.array([1] * n, type=pa.int32()),
        "occupancy_state": pa.array(["handover" if h else "occupied" for h in handovers], type=pa.string()),
        "worker_handover": pa.array(handovers, type=pa.bool_()),
        "sub_workers_count": pa.array([1 if h else 0 for h in handovers], type=pa.int32()),
        "active_zone_id": pa.array(zone_names, type=pa.string()),
        "zone_onehot": pa.array(onehots, type=schema.field("zone_onehot").type),
        "pose_features": pose_struct,
        "wrist_track_id": pa.nulls(n, type=pa.int32()),
        "wrist_xy": pa.nulls(n, type=schema.field("wrist_xy").type),
        "valid_pose_ratio": pa.array([0.94] * n, type=pa.float32()),
        "pose_missing": pa.array([False] * n, type=pa.bool_()),
        "recording_gap": pa.array([False] * n, type=pa.bool_()),
    }
    table = pa.Table.from_arrays([data[f.name] for f in schema], schema=schema)
    with staged(path) as tmp:
        pq.write_table(table, tmp, compression="zstd")


def _demo_template_doc():
    start, end = DEMO_TRUTH_CYCLES[0][1], DEMO_TRUTH_CYCLES[0][2]
    return {
        "schema_version": "1.0",
        "template_id": "tpl_line_a_v1",
        "target_seat_zone_id": "bench",
        "source_video_run": DEMO_PROJECT_ID,
        "start_sec": start,
        "end_sec": end,
        "duration_sec": round(end - start, 6),
        "duration_bounds_ratio": [0.6, 1.8],
        "boundary_definition": {
            "start_event_text": "作業者が部品供給棚へ手を伸ばし、ワーク把持を開始した瞬間",
            "end_event_text": "完成品を右側の完成品トレイへ置き、手を離した瞬間",
            "start_ref_images": ["ref_start_m1.jpg", "ref_start_0.jpg", "ref_start_p1.jpg"],
            "end_ref_images": ["ref_end_m1.jpg", "ref_end_0.jpg", "ref_end_p1.jpg"],
        },
        "landmarks": [
            {"id": "lm_pick", "role": "shelf_pick", "offset_sec": 1.8, "window_sec": 2.0},
            {"id": "lm_assemble", "role": "bench_work", "offset_sec": 6.5, "window_sec": 3.0},
            {"id": "lm_place", "role": "output_place", "offset_sec": 11.4, "window_sec": 2.0},
        ],
        "negative_examples": [],
    }


def _demo_candidates_doc():
    specs = [
        # (cycle_id, start, end, coarse_s, coarse_e, conf, triage, refined, sm, em, flags, dist, pq, occ)
        ("CYC-001", 6.1, 19.1, 6.5, 19.6, 0.942, "auto_ok", True, 0.91, 0.89, [], 0.082, 0.96, 0.01),
        ("CYC-002", 24.7, 36.8, 25.1, 37.4, 0.748, "review", True, 0.78, 0.73, ["worker_handover"], 0.164, 0.88, 0.06),
        ("CYC-003", 43.2, 57.3, 43.6, 57.3, 0.684, "review", False, 0.81, 0.62, ["end_unresolved"], 0.198, 0.84, 0.09),
        ("CYC-004", 60.4, 72.9, 60.8, 73.2, 0.918, "auto_ok", True, 0.90, 0.88, [], 0.094, 0.95, 0.02),
    ]
    rows = []
    for (cid, s, e, cs, ce, conf, triage, refined, sm, em, flags, dist, pose_q, occ) in specs:
        mid = round((s + e) / 2, 2)
        rows.append({
            "cycle_id": cid,
            "template_id": "tpl_line_a_v1",
            **interval_fields(s, e),
            "confidence": conf,
            "triage_level": triage,
            "coarse_start_sec": cs,
            "coarse_end_sec": ce,
            "boundary_refined": refined,
            "start_margin_score": sm,
            "end_margin_score": em,
            "flags": flags,
            "evidence": {
                "method": "subsequence_dtw",
                "matched_landmarks": None,
                "total_landmarks": None,
                "dtw_distance_norm": dist,
                "pose_quality": pose_q,
                "occluded_ratio": occ,
                "path": [
                    {"id": "start", "offset_sec": 0.0, "timeline_sec": s},
                    {"id": "mid", "offset_sec": round((e - s) / 2, 2), "timeline_sec": mid},
                    {"id": "end", "offset_sec": round(e - s, 2), "timeline_sec": e},
                ],
            },
        })
    doc = {
        "schema_version": "1.0",
        "stage": "refined",
        "run_id": DEMO_PROJECT_ID,
        "seat_zone_id": "bench",
        "states_path": "seat_states.parquet",
        "template_path": "template.json",
        "candidates": rows,
    }
    schemas.candidates(doc)
    return doc


def write_candidates_csv(candidates_doc, csv_path):
    columns = [
        "cycle_id", "template_id", "start_sec", "end_sec", "duration_sec",
        "start_hms", "end_hms", "confidence", "triage_level",
        "coarse_start_sec", "coarse_end_sec", "boundary_refined",
        "start_margin_score", "end_margin_score", "flags",
    ]
    with staged(csv_path) as tmp:
        with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in candidates_doc["candidates"]:
                writer.writerow({**row, "flags": json.dumps(row["flags"], ensure_ascii=False)})


def ensure_demo_project(projects_root, *, force=False):
    """Create the synthetic demo project under projects_root/demo_line_a if missing."""
    project_dir = Path(projects_root) / DEMO_PROJECT_ID
    marker = project_dir / "candidates.json"
    video_path = project_dir / "videos" / "demo_cam01.mp4"
    if not force and marker.is_file() and video_path.is_file():
        return project_dir

    project_dir.mkdir(parents=True, exist_ok=True)
    _write_demo_video(video_path)
    ingest([video_path], project_dir / "timeline.json", fps=2.0)

    zones_doc = _demo_zones_doc()
    schemas.zones(zones_doc)
    write_json(project_dir / "zones.json", zones_doc, indent=2)

    _write_demo_states(project_dir / "seat_states.parquet", zones_doc)

    template_doc = _demo_template_doc()
    schemas.template(template_doc)
    write_json(project_dir / "template.json", template_doc, indent=2)

    candidates_doc = _demo_candidates_doc()
    write_json(project_dir / "candidates.json", candidates_doc, indent=2)
    write_candidates_csv(candidates_doc, project_dir / "candidates.csv")

    # Ground-truth CSV for immediate evaluation testing
    with staged(project_dir / "ground_truth.csv") as tmp:
        with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["cycle_id", "start_sec", "end_sec"])
            for cid, s, e in DEMO_TRUTH_CYCLES:
                writer.writerow([cid, s, e])

    # Project metadata & empty review state
    meta = {
        "project_id": DEMO_PROJECT_ID,
        "name": "デモ工程: 組立ライン A1（合成データ）",
        "is_demo": True,
        "video_paths": [str(video_path.resolve())],
        "seat_zone_id": "bench",
        "ingest_fps": 2.0,
        "refine_fps": 10,
        "refine_radius": 12.0,
    }
    write_json(project_dir / "project.json", meta, indent=2)
    write_json(
        project_dir / "reviews.json",
        {
            "CYC-001": {"status": "ok", "note": "開始・終了境界ともに明瞭", "bank_added": False},
        },
        indent=2,
    )
    return project_dir
