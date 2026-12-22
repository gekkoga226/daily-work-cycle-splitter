from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tas_proto import schemas, tas_extract, tas_ingest, zone_editor
from tas_proto.files import read_json, write_json
from tas_proto.tracking import Tracker


@pytest.fixture
def zone(tmp_path, monkeypatch):
    path = tmp_path / "zones.json"
    monkeypatch.setattr(sys, "argv", ["zone_editor", "init", str(path), "--camera-id",
                                      "cam1", "--resolution", "640", "360"])
    zone_editor.main()
    monkeypatch.setattr(sys, "argv", ["zone_editor", "validate", str(path)])
    zone_editor.main()
    return read_json(path)


@pytest.mark.parametrize("field,value", [
    ("polygon_norm", [[0, 0], [0, 1], [2, 1]]),
    ("polygon_norm", [[0, 0], [0, .5], [0, 1]]),
    ("min_dwell_sec", -1), ("priority", True), ("role", "")])
def test_invalid_zone(zone, field, value):
    zone["zones"][0][field] = value
    with pytest.raises(ValueError):
        schemas.zones(zone)


def test_duplicate_zone(zone):
    zone["zones"] *= 2
    with pytest.raises(ValueError):
        schemas.zones(zone)


@pytest.fixture
def template():
    return dict(schema_version="1.0", template_id="cycle", target_seat_zone_id="seat",
                source_video_run="run", start_sec=12., end_sec=312., duration_sec=300.,
                duration_bounds_ratio=[.6, 1.8], boundary_definition={
                    "start_event_text":"contact", "end_event_text":"release",
                    "start_ref_images":["a","b","c"], "end_ref_images":["d","e","f"]},
                landmarks=[dict(id="a", offset_sec=0., window_sec=10., role="start_anchor")],
                negative_examples=[])


def test_template_roundtrip(template, tmp_path):
    path = tmp_path / "template.json"
    write_json(path, template)
    schemas.template(read_json(path))


@pytest.mark.parametrize("key,value", [("start_sec", float("nan")), ("duration_sec", 5),
                                       ("duration_bounds_ratio", [2, 1]), ("schema_version", "2")])
def test_invalid_template(template, key, value):
    template[key] = value
    with pytest.raises(ValueError):
        schemas.template(template)


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    root = tmp_path_factory.mktemp("split")
    files = []
    for i in range(2):
        path = root / f"clip{i}.mp4"
        cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=64x48:rate=10:duration=2"]
        if i:
            cmd += ["-vf", "select='not(eq(mod(n,5),1))'", "-vsync", "vfr"]
        subprocess.run(cmd + ["-metadata", f"creation_time=2026-01-01T00:00:0{3*i}Z",
                              "-c:v", "libx264", str(path)], check=True)
        files.append(path)
    output = root / "index" / "timeline.json"
    tas_ingest.ingest(files, output, 2)
    return output


def test_timestamp_map_and_gap(split):
    doc = read_json(split)
    schemas.timeline(doc)
    assert doc["recording_gap"] == [{"start_sec":2., "end_sec":3., "before_file_idx":1}]
    a,b = doc["segments"]
    assert not a["vfr_warning"] and b["vfr_warning"]
    assert (split.parent / b["path"]).exists()
    assert a["samples"] == [[0,0],[1,5],[2,10],[3,15]]
    assert b["samples"] == [[6,0],[7,4],[8,8],[9,12]]
    # At t=.1 seconds the two nearest PTS are 0 and .2. Choose the earlier one.
    assert list(tas_ingest.sample_grid(b, 10))[1] == [31,0]


@pytest.mark.parametrize("key,value", [("samples", [[0,1]]), ("pts", [2,1]),
                                       ("time_base", "0/1"), ("start_sec", 2)])
def test_corrupt_timeline(split, key, value):
    doc = read_json(split)
    doc["segments"][0][key] = value
    with pytest.raises(ValueError):
        schemas.timeline(doc)


class StubModels:
    def __init__(self, directory):
        pass

    def detect(self, frame):
        return np.array([[16.,12.,48.,36.]]), np.array([.8])

    def pose(self, frame, boxes):
        return np.full((1,17,2), 12.), np.full((1,17), .7)


def test_extract_parquet(split, tmp_path, monkeypatch):
    monkeypatch.setattr(tas_extract, "Models", StubModels)
    output = tmp_path / "pose.parquet"
    tas_extract.extract(split, output, 1, Path("."))
    data = pq.read_table(output)
    assert data.schema == schemas.TRACKS
    assert json.loads(data.schema.metadata[b"tas.grid"]) == {"fps": 1, "spans": [[0, 2], [3, 5]]}
    assert data["timeline_sec"].to_pylist() == [0.,1.,3.,4.]
    assert data["frame_idx"].to_pylist() == [0,10,0,8]
    assert data["source_file_idx"].to_pylist() == [0,0,1,1]
    assert data["track_id"].to_pylist() == [1,1,2,2]
    assert data["bbox_xyxy"][0].as_py() == [.25,.25,.75,.75]
    np.testing.assert_allclose(data["keypoints"][0].as_py(), [[12/64,.25,.7]] * 17)
    assert pq.ParquetFile(output).metadata.row_group(0).column(0).compression == "ZSTD"


def test_no_people(split, tmp_path, monkeypatch):
    monkeypatch.setattr(tas_extract, "Models", StubModels)
    monkeypatch.setattr(StubModels, "detect", lambda *a: (np.empty((0,4)),np.empty(0)))
    output = tmp_path / "empty.parquet"
    tas_extract.extract(split, output, None, Path("."))
    table = pq.read_table(output)
    assert table.num_rows == 0 and table.schema == schemas.TRACKS


def test_bad_keypoint_shape():
    with pytest.raises(pa.ArrowInvalid):
        pa.Table.from_pylist([{"keypoints": [[1,1,1]] * 16}], schema=schemas.TRACKS)


def test_failed_decode_preserves_output(split, tmp_path, monkeypatch):
    doc = read_json(split)
    doc["segments"][-1]["pts"][4] += 1
    corrupted = split.parent / "changed.json"
    write_json(corrupted, doc)
    output = tmp_path / "pose.parquet"
    output.write_bytes(b"old")
    monkeypatch.setattr(tas_extract, "Models", StubModels)
    with pytest.raises(ValueError, match="Decode disagrees"):
        tas_extract.extract(corrupted, output, None, Path("."))
    assert output.read_bytes() == b"old"


def test_tracking_low_score_and_reactivation():
    tr = Tracker()
    box = np.array([[0.,0.,10.,20.]])
    def update(sec, confidence):
        return tr.update(box, np.array([confidence]), sec)
    assert update(0., .35) == {}
    assert update(.5, .8) == {0:1}
    assert update(1., .35) == {0:1}
    assert update(1.5, 0.) == {}
    assert update(2., .35) == {}
    assert update(2.5, .9) == {0:1}
    assert update(6., .9) == {0:2}
