"""Independent clock truth and seat-state synthesis. No truth is passed to either CLI."""
import csv
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.optimize import linear_sum_assignment

from tas_proto import schemas, synth_generator, tas_ingest, tas_match, tas_refine, tas_state
from tas_proto.files import read_json, write_json
from tas_proto.match_signal import POSE, distance, load_signal
from tas_proto.seat_pose import Regions
from tas_proto.synth_generator import zone_config
from tas_proto.tas_bank_add import add
from tas_proto.tas_state import state_schema
from tas_proto.tas_refine import refine

PHASES = np.array([0, .065, .155, .28, .37, .49, .61, .73, .82, .91, 1.])
ZONES = np.array(["bench","shelf","bench","bench","output","bench","shelf","bench","output","bench"])
POSE_LEVEL = np.array([.1, .7, -.6, .9, -.3, 1.1, -.7, .55, -.4, .8])


def scenario(seconds, reference=False):
    clock = 15.23 if reference else 37.26
    events = []
    for slow, fast in ([(1.,1.)] if reference else [(.7,.7),(1.5,1.5),(.7,1.5)]):
        pause = 0 if reference else 12.
        end = clock + seconds/2/slow + pause + seconds/2/fast
        events.append((clock, end, slow, fast, pause))
        clock = end + 63.37
    return events, clock


def state_file(path, seconds, events, stop, fps, seed, distractor):
    rng = np.random.default_rng(seed)
    times = np.arange(math.ceil(stop*fps))/fps
    n = len(times)
    zone = np.full(n, "bench", dtype=object)
    level = np.full(n, -2.2)
    phase = times.copy()
    missing = np.zeros(n, bool)
    for a,b,v1,v2,pause in events:
        inside = (times >= a) & (times < b)
        local = times[inside]-a
        half = seconds/2/v1
        progress = np.minimum(local,half)*v1 + np.maximum(local-half-pause,0)*v2
        stage = np.searchsorted(PHASES[1:], progress/seconds)
        level[inside], zone[inside] = POSE_LEVEL[stage], ZONES[stage]
        phase[inside] = progress
        if pause:
            missing |= (times >= a+.42*(b-a)) & (times < a+.42*(b-a)+5)
    if distractor:
        # A partial shelf/bench sequence after every true cycle, including the last.
        for _,b,*_ in events:
            for j in range(3):
                mask = (times >= b+6+7*j) & (times < b+13+7*j)
                level[mask], zone[mask] = POSE_LEVEL[j], ZONES[j]
    zone[missing] = None
    schema = state_schema(Regions(zone_config(),"bench"), fps)
    features = {}
    for k,field in enumerate(schema.field("pose_features").type):
        values = level*(.7+.06*k) + .11*np.sin(phase*.5+k) + rng.normal(0,.015,n)
        if pa.types.is_boolean(field.type):
            values = values > 0
        elif "speed" in field.name:
            values = np.abs(values)
        features[field.name] = pa.array(values, type=field.type,
            mask=missing | ((times % 19 < .5) if k == 0 else False))
    data = dict(timeline_sec=times, seat_zone_id=["bench"]*n, active_zone_id=zone,
                pose_features=pa.StructArray.from_arrays(list(features.values()), names=list(features)),
                pose_missing=missing, recording_gap=np.zeros(n,bool), worker_handover=np.zeros(n,bool),
                occupancy_state=np.where(missing, "occluded", "occupied"),
                valid_pose_ratio=np.where(missing, 0., 1.))
    arrays = [pa.array(data[f.name],type=f.type) if f.name in data else pa.nulls(n,f.type) for f in schema]
    pq.write_table(pa.Table.from_arrays(arrays,schema=schema),path,row_group_size=4096)


def definition(a,b):
    return dict(schema_version="1.0", template_id="original", target_seat_zone_id="bench",
                source_video_run="reference", start_sec=a, end_sec=b, duration_sec=b-a,
                duration_bounds_ratio=[.6,1.8], boundary_definition={
                    "start_event_text":"hands engage", "end_event_text":"hands release",
                    "start_ref_images":["s1","s2","s3"], "end_ref_images":["e1","e2","e3"]},
                landmarks=[],negative_examples=[])


def inputs(root, minutes):
    seconds = minutes*60
    for reference in (True,False):
        path = root/("reference" if reference else "query")
        path.mkdir()
        events, stop = scenario(seconds, reference)
        for fps,name in [(2,"seat_states.parquet"), (5,"seat_states_fine.parquet")]:
            state_file(path/name, seconds, events, stop, fps, 109+fps+19*reference, not reference)
        if reference:
            write_json(root/"template.json", definition(*events[0][:2]))
    return [x[:2] for x in events]


def evaluate(rows, truth):
    pred = [(r["start_sec"], r["end_sec"]) for r in rows]
    weights = np.zeros((len(truth),len(rows)))
    for i,(a,b) in enumerate(truth):
        for j,(c,d) in enumerate(pred):
            weights[i,j] = max(0,min(b,d)-max(a,c))/(max(b,d)-min(a,c))
    i,j = linear_sum_assignment(weights, maximize=True)
    hits = [(a,b) for a,b in zip(i,j) if weights[a,b]>=.5]
    errors = [abs(truth[a][s]-pred[b][s]) for a,b in hits for s in (0,1)]
    return len(hits), len(rows)-len(hits), errors


@pytest.mark.parametrize("minutes",[5,30,120])
def test_acceptance(minutes,tmp_path):
    truth = inputs(tmp_path,minutes)
    path = tmp_path/"query"
    coarse = tmp_path/"coarse.json"
    doc = tas_match.match(path/"seat_states.parquet",tmp_path/"template.json",coarse)
    refined = refine(coarse,tmp_path/"out.json",tmp_path/"out.csv",
                     fine_states=path/"seat_states_fine.parquet",fps=5)
    hits, fp, errors = evaluate(refined["candidates"],truth)
    print(f"minutes={minutes} truth={truth} hits={hits} fp={fp} errors_sec={errors} "
          f"coarse={evaluate(doc['candidates'],truth)}")
    assert hits == len(truth) and np.median(errors) <= .5
    assert all(c["boundary_refined"] for c in refined["candidates"] if c["confidence"] >= .8)
    assert [r["cycle_id"] for r in doc["candidates"]] == [r["cycle_id"] for r in refined["candidates"]]
    assert all(c["evidence"]["method"] == ("subsequence_dtw" if minutes==5 else "landmark_dp")
               for c in doc["candidates"])


def test_bank_and_cli(tmp_path):
    inputs(tmp_path,5)
    query = tmp_path/"query"
    states = query/"seat_states.parquet"
    definition_path = tmp_path/"template.json"
    coarse = tmp_path/"coarse.json"
    output = tmp_path/"bank"/"templates.json"
    def cli(name,*args):
        subprocess.run([str(Path(sys.executable).with_name(name+".exe")), *map(str,args)], check=True)
    cli("tas-match",states,definition_path,"--output",coarse)
    cli("tas-refine",coarse,"--fine-states",query/"seat_states_fine.parquet","--fps","5",
        "--output",tmp_path/"out.json")
    cli("tas-bank-add",tmp_path/"out.json","CYC-001","--id","checked","--label","positive","--bank",output)
    bank = read_json(output)
    assert len(bank["templates"]) == 2
    add(tmp_path/"out.json","CYC-001",output,"checked","positive")
    assert read_json(output) == bank
    with pytest.raises(ValueError,match="already exists"):
        add(tmp_path/"out.json","CYC-002",output,"checked","positive")
    add(tmp_path/"out.json","CYC-002",output,"confuser","negative")
    doc = tas_match.match(states,output,tmp_path/"repeat.json")
    assert len(doc["candidates"]) >= 3
    assert any("negative_overlap" in c["flags"] for c in doc["candidates"])
    assert not output.with_name("templates.json.lock").exists()


def test_mask_and_nms():
    a = np.array([1.,.2,np.nan])
    b = np.array([1.,.2,9.])
    assert distance(a,b)==0
    rows = [dict(start_sec=i,end_sec=i+10,duration_sec=10,confidence=v,template_id="t")
            for i,v in [(0,.7),(3,.9),(13,.8)]]
    assert tas_match.nms(rows)==rows[1:]


def test_stationary_reaches_after_seat_confirmation(tmp_path):
    # The first reach includes seat-acquisition latency. The repeat is slower,
    # with a different projected shoulder span. A reverse reach is unrelated.
    rng = np.random.default_rng(17)
    tracks = []
    truth = [(0., 8.), (15., 25.)]
    for step in range(90):
        t = step/2
        phase = 0.
        for start, end in truth:
            if start <= t < end:
                phase = (t-start)/(end-start)
        if 32 <= t < 40:
            phase = (40-t)/8
        row = synth_generator.person(step, 7, .5, .84, 0., rng)
        xy = np.array(row["keypoints"])
        xy[9:11, 0] += np.interp(phase, [0, .2, .4, .7, .82, 1], [0, -.1, -.11, .18, .18, 0])
        if t >= 8:
            xy[5:7, 0] = .5 + .45*(xy[5:7, 0]-.5)
        row["keypoints"] = xy.tolist()
        tracks.append(row)
    tracks_path = tmp_path/"tracks.parquet"
    zones = tmp_path/"zones.json"
    states = tmp_path/"states.parquet"
    tpl = tmp_path/"template.json"
    pq.write_table(pa.Table.from_pylist(tracks, schema=schemas.TRACKS), tracks_path)
    write_json(zones, zone_config())
    tas_state.build_states(tracks_path, zones, states)
    write_json(tpl, {**definition(*truth[0]), "source_video_run": tmp_path.name})

    def intervals(path):
        return tas_match.match(path, tpl, tmp_path/"out.json")["candidates"]

    table = pq.read_table(states)
    assert table["occupancy_state"].to_pylist()[:4] == ["empty"]*4
    legacy = tmp_path/"legacy.parquet"
    pq.write_table(table.drop(["wrist_track_id", "wrist_xy"]), legacy)
    assert evaluate(intervals(legacy), truth)[0] == 1
    rows = intervals(states)
    assert all(r["evidence"]["method"] == "wrist_trajectory" for r in rows)
    hits, fp, errors = evaluate(rows, truth)
    assert (hits, fp) == (2, 0)
    assert max(errors) <= 1.

    # A different track during dwell cannot borrow the confirmed worker's hands.
    ids = table["wrist_track_id"].to_pylist()
    ids[:2] = [8, 8]
    pq.write_table(table.set_column(table.schema.get_field_index("wrist_track_id"),
                                    "wrist_track_id", pa.array(ids, type=pa.int32())), states)
    wrists = load_signal(states, "bench", {}).wrists
    assert np.isnan(wrists[:2]).all() and np.isfinite(wrists[2:4]).all()


def test_synth_generator_pipeline(tmp_path):
    ref_dir = tmp_path / "reference"
    qry_dir = tmp_path / "query"
    ref_truth = synth_generator.generate(ref_dir, minutes=5, cycles=1, events=(), seed=101)
    qry_truth = synth_generator.generate(
        qry_dir, minutes=5, cycles=2,
        events=("crossing", "helper", "handover", "occlusion", "interruption", "speed"),
        seed=202,
    )
    tas_state.build_states(ref_dir / "tracks_pose.parquet", ref_dir / "zones.json", ref_dir / "seat_states.parquet")
    tas_state.build_states(qry_dir / "tracks_pose.parquet", qry_dir / "zones.json", qry_dir / "seat_states.parquet")
    c0 = ref_truth["cycles"][0]
    write_json(tmp_path / "template.json", definition(c0["start_sec"], c0["end_sec"]))
    doc = tas_match.match(qry_dir / "seat_states.parquet", tmp_path / "template.json", tmp_path / "coarse.json")
    schemas.candidates(doc)
    truth = [(c["start_sec"], c["end_sec"]) for c in qry_truth["cycles"]]
    hits, fp, errors = evaluate(doc["candidates"], truth)
    assert hits == len(truth) and fp == 0
    assert all("worker_handover" in c["flags"] for c in doc["candidates"])
    assert max(errors) <= 1.0


def test_recording_gap_and_explicit_landmarks(tmp_path):
    truth = inputs(tmp_path, 30)
    # Explicit landmarks including two close offsets that round to the same 1s grid step.
    tpl = read_json(tmp_path / "template.json")
    dur = tpl["duration_sec"]
    tpl["landmarks"] = [
        dict(id="LM-start", offset_sec=0.0, window_sec=12.0, role="start_anchor"),
        dict(id="LM-1a", offset_sec=dur * 0.155, window_sec=12.0, role="mid_step"),
        dict(id="LM-1b", offset_sec=dur * 0.155 + 0.1, window_sec=12.0, role="mid_step"),
        dict(id="LM-2", offset_sec=dur * 0.37, window_sec=12.0, role="mid_step"),
        dict(id="LM-3", offset_sec=dur * 0.61, window_sec=12.0, role="mid_step"),
        dict(id="LM-4", offset_sec=dur * 0.82, window_sec=12.0, role="mid_step"),
        dict(id="LM-end", offset_sec=dur, window_sec=12.0, role="end_anchor"),
    ]
    write_json(tmp_path / "template.json", tpl)
    # Inject a recording gap right across the middle of the first cycle.
    qpath = tmp_path / "query" / "seat_states.parquet"
    table = pq.read_table(qpath)
    times = table["timeline_sec"].to_numpy()
    mid = 0.5 * (truth[0][0] + truth[0][1])
    gap = (times >= mid) & (times < mid + 2.0)
    idx = table.schema.get_field_index("recording_gap")
    table = table.set_column(idx, "recording_gap", pa.array(gap, type=pa.bool_()))
    pq.write_table(table, qpath)
    doc = tas_match.match(qpath, tmp_path / "template.json", tmp_path / "coarse.json")
    schemas.candidates(doc)
    hits, fp, _ = evaluate(doc["candidates"], truth[1:])
    assert hits == len(truth) - 1 and fp == 0
    assert all(not (c["start_sec"] < mid < c["end_sec"]) for c in doc["candidates"])


def test_video_window_refine_across_split_mp4(tmp_path, monkeypatch):
    # Two split MP4s (part1: 0..20s CFR, part2: 20..40s VFR) with a cycle spanning [10.4, 30.6).
    # Person stays in bench (same track_id) while switching arm pose via frame color.
    def make_clip(out, color, dur):
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=128x72:r=10:d={dur}",
             "-g", "10", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
            check=True,
        )

    c1, c2, p1 = tmp_path / "p1a.mp4", tmp_path / "p1b.mp4", tmp_path / "part1.mp4"
    c3, c4, p2 = tmp_path / "p2a.mp4", tmp_path / "p2b.mp4", tmp_path / "part2.mp4"
    make_clip(c1, "black", 10.4)
    make_clip(c2, "red", 9.6)
    (tmp_path / "l1.txt").write_text("file 'p1a.mp4'\nfile 'p1b.mp4'\n", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(tmp_path / "l1.txt"),
         "-c:v", "libx264", "-g", "10", "-metadata", "creation_time=2026-01-01T00:00:00Z", str(p1)],
        check=True,
    )
    make_clip(c3, "red", 10.6)
    make_clip(c4, "black", 9.4)
    (tmp_path / "l2.txt").write_text("file 'p2a.mp4'\nfile 'p2b.mp4'\n", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(tmp_path / "l2.txt"),
         "-vf", "select='not(eq(mod(n,11),1))'", "-vsync", "vfr",
         "-c:v", "libx264", "-g", "10", "-metadata", "creation_time=2026-01-01T00:00:20Z", str(p2)],
        check=True,
    )
    timeline_path = tmp_path / "timeline.json"
    tas_ingest.ingest([p1, p2], timeline_path, 2.0)
    zones_path = tmp_path / "zones.json"
    zdoc = synth_generator.zone_config()
    zdoc["reference_resolution"] = [128, 72]
    write_json(zones_path, zdoc)

    class PoseSwitchModels:
        def __init__(self, directory):
            pass

        def detect(self, frame):
            return np.array([[48.0, 26.0, 80.0, 68.0]]), np.array([0.95])

        def pose(self, frame, boxes):
            active = int(frame[0, 0, 2]) > 128
            xy = (synth_generator.BODY + [0.5, 0.84]) * [128, 72]
            if active:
                xy[[7, 9], 0] += 8.0
                xy[[8, 10], 0] -= 8.0
                xy[[9, 10], 1] -= 14.0
            return xy[None, :, :], np.full((1, 17), 0.95)

    monkeypatch.setattr(tas_refine, "Models", PoseSwitchModels)
    # Build dummy coarse states/template/coarse candidates offset by ~1s from true [10.4, 30.6).
    from tas_proto.tas_extract import extract
    from tas_proto import tas_extract
    monkeypatch.setattr(tas_extract, "Models", PoseSwitchModels)
    tracks_path = tmp_path / "tracks_pose.parquet"
    extract(timeline_path, tracks_path, 2.0, tmp_path)
    states_path = tmp_path / "seat_states.parquet"
    tas_state.build_states(tracks_path, zones_path, states_path, timeline=timeline_path)
    tpl_path = tmp_path / "template.json"
    write_json(tpl_path, {**definition(10.4, 30.6), "source_video_run": tmp_path.name,
                          "states_path": "seat_states.parquet"})
    coarse_path = tmp_path / "coarse.json"
    coarse_doc = dict(
        schema_version="1.0", stage="coarse", run_id=tmp_path.name, seat_zone_id="bench",
        states_path="seat_states.parquet", template_path="template.json",
        candidates=[dict(
            cycle_id="CYC-001", template_id="original",
            **tas_match.interval_fields(9.5, 31.5),
            confidence=0.92, triage_level="auto_ok", boundary_refined=False,
            start_margin_score=0.8, end_margin_score=0.8, flags=[],
            evidence=dict(method="subsequence_dtw", matched_landmarks=None, total_landmarks=None,
                          dtw_distance_norm=0.05, pose_quality=1.0, occluded_ratio=0.0, path=[]),
        )],
    )
    write_json(coarse_path, coarse_doc)
    out_json = tmp_path / "candidates.json"
    out_csv = tmp_path / "candidates.csv"
    refined = refine(coarse_path, out_json, out_csv, timeline=timeline_path, zones=zones_path,
                     models_dir=tmp_path, fps=5, radius=3.0)
    schemas.candidates(refined)
    c = refined["candidates"][0]
    assert c["boundary_refined"] is True
    assert abs(c["start_sec"] - 10.4) <= 0.21
    assert abs(c["end_sec"] - 30.6) <= 0.21
    assert c["coarse_start_sec"] == 9.5 and c["coarse_end_sec"] == 31.5
    raw_csv = out_csv.read_bytes()
    assert raw_csv.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(out_csv.read_text(encoding="utf-8-sig").splitlines()))
    assert len(rows) == 1 and rows[0]["cycle_id"] == "CYC-001"


def test_unresolved_boundary_and_overwrite_protection(tmp_path):
    inputs(tmp_path, 5)
    query = tmp_path / "query"
    states = query / "seat_states.parquet"
    fine = query / "seat_states_fine.parquet"
    tpl = tmp_path / "template.json"
    coarse = tmp_path / "coarse.json"
    doc = tas_match.match(states, tpl, coarse)
    # Overwrite protection checks.
    with pytest.raises(ValueError, match="overwrite"):
        tas_match.match(states, tpl, states)
    with pytest.raises(ValueError, match="overwrite"):
        refine(coarse, coarse, tmp_path / "out.csv", fine_states=fine, fps=5)
    # Occlude the entire search window around CYC-001 start -> start_unresolved, fallback to coarse.
    table = pq.read_table(fine)
    times = table["timeline_sec"].to_numpy()
    start0 = doc["candidates"][0]["start_sec"]
    mask_start = (times >= start0 - 13) & (times <= start0 + 13)
    # Also occlude a single frame at CYC-001 end -> should still refine via 5s profile!
    end0 = doc["candidates"][0]["end_sec"]
    mask_single = np.abs(times - end0) < 0.11
    missing = table["pose_missing"].to_numpy() | mask_start | mask_single
    occ = np.where(missing, "occluded", table["occupancy_state"].to_numpy().astype(str))
    valid = np.where(missing, 0.0, table["valid_pose_ratio"].to_numpy())
    table = table.set_column(table.schema.get_field_index("pose_missing"), "pose_missing",
                             pa.array(missing, type=pa.bool_()))
    table = table.set_column(table.schema.get_field_index("occupancy_state"), "occupancy_state",
                             pa.array(occ, type=pa.string()))
    table = table.set_column(table.schema.get_field_index("valid_pose_ratio"), "valid_pose_ratio",
                             pa.array(valid, type=pa.float32()))
    fine_occ = tmp_path / "fine_occ.parquet"
    pq.write_table(table, fine_occ)
    out = refine(coarse, tmp_path / "out.json", tmp_path / "out.csv", fine_states=fine_occ, fps=5)
    c0 = out["candidates"][0]
    assert "start_unresolved" in c0["flags"]
    assert c0["boundary_refined"] is False
    assert c0["start_sec"] == start0
    assert "end_unresolved" not in c0["flags"]


def test_candidates_schema_validation(tmp_path):
    inputs(tmp_path, 5)
    doc = tas_match.match(tmp_path / "query" / "seat_states.parquet",
                          tmp_path / "template.json", tmp_path / "coarse.json")
    schemas.candidates(doc)
    bad = {**doc, "stage": "unknown"}
    with pytest.raises(ValueError, match="stage"):
        schemas.candidates(bad)
    bad_conf = {**doc, "candidates": [{**doc["candidates"][0], "confidence": 1.5}]}
    with pytest.raises(ValueError, match="confidence"):
        schemas.candidates(bad_conf)


