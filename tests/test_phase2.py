import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tas_proto import schemas, synth_generator as synth
from tas_proto.files import write_json
from tas_proto.tas_state import build_states


def convert(path, **kwargs):
    out = path / "seat_states.parquet"
    build_states(path / "tracks_pose.parquet", path / "zones.json", out, **kwargs)
    return pq.read_table(out)


@pytest.fixture(scope="module")
def scenario(tmp_path_factory):
    path = tmp_path_factory.mktemp("scenario")
    synth.generate(path, events=["crossing", "helper", "handover", "occlusion"])
    return convert(path).to_pylist()


def test_crossing_and_helper(scenario):
    # The passer spends 3 s in the aisle and 1 s skimming the seat.
    assert len(scenario) == 600
    for row in scenario[72:80]:
        assert (row["primary_track_id"], row["sub_workers_count"]) == (1, 0)
    for idx, row in enumerate(scenario[144:160]):
        assert (row["primary_track_id"], row["sub_workers_count"]) == (1, int(idx >= 4))
        assert row["pose_features"]["hands_distance"] is not None
    assert all(r["primary_track_id"] == 1 for r in scenario[4:224])


def test_handover(scenario):
    assert [r["timeline_sec"] for r in scenario if r["worker_handover"]] == [112.]
    assert scenario[224]["occupancy_state"] == "handover"
    assert all(r["primary_track_id"] == 2 for r in scenario[224:])
    assert scenario[224]["pose_features"]["left_wrist_speed"] is None
    assert scenario[225]["pose_features"]["left_wrist_speed"] is not None
    assert scenario[224]["active_zone_id"] == "bench"


def test_full_five_second_dropout(scenario):
    masked = [r for r in scenario if r["occupancy_state"] == "occluded"]
    assert [r["timeline_sec"] for r in masked] == [240 + i/2 for i in range(10)]
    for r in masked:
        assert r["primary_track_id"] == 2 and r["pose_missing"] and not r["recording_gap"]
        assert r["pose_features"] is r["active_zone_id"] is r["valid_pose_ratio"] is None
    assert scenario[490]["occupancy_state"] == "occupied"
    assert scenario[490]["pose_features"]["right_wrist_speed"] is None
    assert [r["timeline_sec"] for r in scenario] == [i/2 for i in range(600)]


def test_related_zones_and_rolling_mean(scenario):
    assert scenario[36]["active_zone_id"] == "shelf"
    assert scenario[36]["zone_onehot"] == [.75, .25, 0, 0, 0]
    assert scenario[39]["zone_onehot"] == [0, 1, 0, 0, 0]
    assert scenario[560]["active_zone_id"] == "output"
    assert scenario[483]["zone_onehot"] == [0, 0, 0, 0, 1]


def small_input(path, poses, spans=None, zones=None):
    schema = schemas.indexed_tracks(2., spans) if spans is not None else schemas.TRACKS
    pq.write_table(pa.Table.from_pylist(poses, schema=schema), path / "tracks_pose.parquet")
    write_json(path / "zones.json", zones or synth.zone_config())


def track(step, ident=7, x=.5, y=.84):
    # Use identical local geometry at every time to test true zero velocity.
    return synth.person(step, ident, x, y, 0., np.random.default_rng(0))


def test_per_joint_nulls_ankle_fallback_and_normalization(tmp_path):
    poses = [track(i) for i in range(12)]
    for i, p in enumerate(poses):
        xy = np.array(p["keypoints"])
        xy[15:, 2] = 0  # The hip midpoint is sufficient.
        if i == 6:
            xy[9, 2] = .1
        if i == 9:
            xy[:, :2] = xy[:, :2] * .8 + [.07, .12]
        p["keypoints"] = xy.tolist()
    small_input(tmp_path, poses)
    rows = convert(tmp_path).to_pylist()
    f = [r["pose_features"] for r in rows]
    assert f[5]["left_wrist_speed"] == 0.
    assert f[6]["left_wrist_x"] is f[6]["hands_distance"] is f[7]["left_wrist_speed"] is None
    assert rows[6]["valid_pose_ratio"] == pytest.approx(14/17)
    assert f[6]["right_wrist_speed"] == 0 and not rows[6]["pose_missing"]
    for key in f[8]:
        assert f[9][key] == pytest.approx(f[8][key], abs=1e-5)
    xy = np.array(poses[8]["keypoints"])[:, :2] * [1280, 720]
    expected_y = (xy[9, 1] - xy[5:7, 1].mean()) / np.linalg.norm(xy[5] - xy[6])
    assert f[8]["left_wrist_y"] == pytest.approx(expected_y)


def test_crossing_overlap_and_low_confidence_with_helper(tmp_path):
    poses = []
    for i in range(26):
        p = track(i)
        if 12 <= i < 16:
            for joint in p["keypoints"][:9]:
                joint[2] = .1
        if not 16 <= i < 20:
            poses.append(p)
        if i >= 6:
            poses.append(track(i, 8, .5 if 10 <= i < 12 else .64))
    small_input(tmp_path, poses)
    rows = convert(tmp_path).to_pylist()
    assert all(r["primary_track_id"] == 7 for r in rows[4:])
    assert all(r["occupancy_state"] == "occluded" and r["pose_missing"] for r in rows[10:20])
    assert rows[12]["valid_pose_ratio"] == pytest.approx(8/17)
    assert rows[20]["occupancy_state"] == "occupied" and not rows[20]["worker_handover"]


def test_positive_exit_and_new_arrival_without_overlap(tmp_path):
    poses = [track(i) for i in range(10)] + [track(10, y=.45)]
    poses += [track(i, 10) for i in range(10, 20)]
    small_input(tmp_path, poses)
    rows = convert(tmp_path).to_pylist()
    assert all(r["occupancy_state"] != "empty" for r in rows[4:])
    assert rows[14]["worker_handover"] and rows[14]["primary_track_id"] == 10


def test_lone_passer_cannot_claim_empty_seat(tmp_path):
    poses = [track(i, x=.67, y=.84 if 6 <= i < 9 else .45) for i in range(14)]
    small_input(tmp_path, poses)
    rows = convert(tmp_path).to_pylist()
    assert all(r["occupancy_state"] == "empty" and r["primary_track_id"] is None for r in rows)
    assert all(r["sub_workers_count"] == 0 for r in rows)


def test_unseen_departure_then_new_track(tmp_path):
    small_input(tmp_path, [track(i, 1 if i < 10 else 2) for i in range(26)])
    rows = convert(tmp_path).to_pylist()
    assert all(r["primary_track_id"] == 1 and r["pose_missing"] for r in rows[10:20])
    assert rows[20]["worker_handover"] and rows[20]["primary_track_id"] == 2
    assert all(r["occupancy_state"] != "empty" for r in rows[4:])


def test_recording_gap_resets_dwell_motion_history_and_id(tmp_path):
    poses = [track(i) for i in [*range(6), *range(8, 14)]]
    small_input(tmp_path, poses, [[0, 3], [4, 8]])
    rows = convert(tmp_path).to_pylist()
    assert [r["recording_gap"] for r in rows] == [False]*6 + [True]*2 + [False]*8
    assert all(r["pose_missing"] and r["primary_track_id"] is None for r in rows[6:12])
    assert rows[8]["zone_onehot"] == [0, 0, 0, 1, 0]
    assert rows[12]["primary_track_id"] == 7 and not rows[12]["worker_handover"]
    assert rows[12]["pose_features"]["left_wrist_speed"] is None
    assert rows[-1]["occupancy_state"] == "occluded"  # terminal dropout included by metadata


def test_legacy_timeline_extent_and_fps_override(tmp_path):
    small_input(tmp_path, [track(2)])
    doc = dict(schema_version="1.0", fps=1, duration_sec=3., recording_gap=[], warnings=[],
               segments=[dict(path="x.mp4", codec_name="h264", width=64, height=48,
                              creation_time=None, vfr_warning=False, pts=list(range(6)),
                              time_base="1/2", avg_frame_rate="2", r_frame_rate="2",
                              start_sec=0., duration_sec=3., samples=[[0,0],[1,2],[2,4]])])
    index = tmp_path / "timeline.json"
    write_json(index, doc)
    assert convert(tmp_path, timeline=index, fps=2)["timeline_sec"].to_pylist() == [i/2 for i in range(6)]
    assert convert(tmp_path, timeline=index)["timeline_sec"].to_pylist() == [0, 1, 2]


def test_empty_input_and_grace_expiry(tmp_path):
    small_input(tmp_path, [], [[0, 10]])
    assert convert(tmp_path)["pose_missing"].to_pylist() == [True]*20
    small_input(tmp_path, [track(i) for i in range(6)], [[0, 10]])
    rows = convert(tmp_path).to_pylist()
    assert [r["occupancy_state"] for r in rows[6:]] == ["occluded"]*10 + ["empty"]*4
    assert rows[16]["primary_track_id"] is None


def test_workstation_selection_and_priority(tmp_path):
    doc = synth.zone_config()
    doc["zones"].append(dict(doc["zones"][0], zone_id="second", priority=0))
    small_input(tmp_path, [track(i) for i in range(8)], zones=doc)
    with pytest.raises(ValueError, match="workstation"):
        convert(tmp_path)
    assert convert(tmp_path, seat_id="bench")["primary_track_id"].null_count == 8
    assert convert(tmp_path, seat_id="second")["primary_track_id"][-1].as_py() == 7


@pytest.mark.parametrize("kind", ["duplicate", "off_grid", "unordered", "in_gap", "past_end"])
def test_rejected_input_preserves_output(tmp_path, kind):
    poses = [track(2), track(4)]
    if kind == "duplicate":
        poses[1] = poses[0]
    elif kind == "off_grid":
        poses[1]["timeline_sec"] = 1.3
    elif kind == "unordered":
        poses.reverse()
    elif kind == "in_gap":
        poses[1] = track(8)
    else:
        poses[1] = track(12)
    small_input(tmp_path, poses, [[0, 3], [5, 6]])
    out = tmp_path / "seat_states.parquet"
    out.write_bytes(b"prior result")
    with pytest.raises(ValueError):
        convert(tmp_path)
    assert out.read_bytes() == b"prior result"


def test_120_minute_cli(tmp_path):
    subprocess.run([sys.executable, "-m", "tas_proto.synth_generator", str(tmp_path),
                    "--minutes", "120", "--events", "occlusion"], check=True)
    command = Path(sys.executable).with_name("tas-state.exe" if sys.platform == "win32" else "tas-state")
    subprocess.run([command, "tracks_pose.parquet", "zones.json"], cwd=tmp_path, check=True)
    table = pq.read_table(tmp_path / "seat_states.parquet")
    assert table.num_rows == 14400 and table["timeline_sec"][-1].as_py() == 7199.5
    assert table["occupancy_state"].to_pylist().count("occluded") == 10
    assert sum(table["worker_handover"].to_pylist()) == 0
    assert json.loads(table.schema.metadata[b"tas.zone_order"])[0] == {"zone_id":"bench"}


def test_generator_speed_pause_boundaries_and_seed(tmp_path):
    def run(seed):
        truth = synth.generate(tmp_path, cycles=2, events=["speed", "interruption"], seed=seed)
        table = pq.read_table(tmp_path / "tracks_pose.parquet")
        return truth, table
    truth, first = run(21)
    again, second = run(21)
    assert first.equals(second) and truth == again
    assert not run(22)[1].equals(first)
    cycle = truth["cycles"][0]
    assert truth["rates"] == [.7, 1.5]
    assert cycle["start_sec"] == 0 and cycle["end_sec"] == round(150/.7 + 12 + 150/1.5, 1)
    assert truth["cycles"][1]["start_sec"] == cycle["end_sec"]
    start, end = cycle["events"]["interruption"]
    wrists = np.array(first["keypoints"].to_pylist())[:, 9, 1]
    assert np.ptp(wrists[math.ceil(start*2):math.floor(end*2)]) < .005
    assert np.ptp(wrists[:24]) > .1
