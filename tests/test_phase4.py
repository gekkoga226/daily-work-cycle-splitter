"""Tests for Phase 4: evaluate.py, synthetic demo generator, and FastAPI + htmx UI."""
import csv
import io
import json
from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from tas_proto import evaluate, schemas
from tas_proto.files import read_json
from tas_proto.ui.app import create_app
from tas_proto.ui.demo import DEMO_PROJECT_ID, ensure_demo_project


@pytest.fixture()
def client(tmp_path):
    projects_dir = tmp_path / "projects"
    models_dir = tmp_path / "models"
    cache_dir = tmp_path / "cache"
    models_dir.mkdir()
    cache_dir.mkdir()
    app = create_app(projects_dir=projects_dir, models_dir=models_dir, cache_dir=cache_dir, auto_demo=True)
    with TestClient(app) as test_client:
        yield test_client, projects_dir


def test_evaluate_intervals_and_csv(tmp_path):
    truth_csv = tmp_path / "truth.csv"
    with truth_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cycle_id", "start_sec", "end_sec"])
        w.writerow(["GT-1", 10.0, 20.0])
        w.writerow(["GT-2", 30.0, 42.0])
        w.writerow(["GT-3", 60.0, 70.0])

    truth = evaluate.load_truth_csv(truth_csv)
    assert len(truth) == 3

    preds = [
        {"cycle_id": "CYC-001", "start_sec": 10.2, "end_sec": 19.7, "confidence": 0.92},
        {"cycle_id": "CYC-002", "start_sec": 30.8, "end_sec": 43.2, "confidence": 0.78},
        {"cycle_id": "CYC-003", "start_sec": 80.0, "end_sec": 90.0, "confidence": 0.65},  # FP
    ]
    res = evaluate.evaluate_intervals(preds, truth, tiou_threshold=0.5)
    assert res["truth_count"] == 3
    assert res["predicted_count"] == 3
    assert res["matched_count"] == 2
    assert res["false_positives"] == 1
    assert res["false_negatives"] == 1
    assert res["recall"] == pytest.approx(2 / 3, abs=1e-5)
    # Errors: |10-10.2|=0.2, |20-19.7|=0.3, |30-30.8|=0.8, |42-43.2|=1.2 -> median=0.55, @1s=3/4=0.75
    assert res["boundary_count"] == 4
    assert res["boundary_error_median_sec"] == pytest.approx(0.55, abs=1e-5)
    assert res["boundary_error_within_1s_count"] == 3
    assert res["boundary_error_within_1s_rate"] == pytest.approx(0.75, abs=1e-5)
    assert res["boundary_error_p95_sec"] == pytest.approx(1.14, abs=1e-3)


def test_demo_project_valid_schemas(tmp_path):
    pdir = ensure_demo_project(tmp_path)
    schemas.timeline(read_json(pdir / "timeline.json"))
    schemas.zones(read_json(pdir / "zones.json"))
    schemas.template(read_json(pdir / "template.json"))
    schemas.candidates(read_json(pdir / "candidates.json"))
    assert (pdir / "videos" / "demo_cam01.mp4").is_file()
    assert (pdir / "candidates.csv").is_file()
    assert (pdir / "ground_truth.csv").is_file()


def test_all_five_screens_and_static_offline(client):
    tc, _ = client
    root = tc.get("/", follow_redirects=False)
    assert root.status_code == 302
    assert root.headers["location"] == f"/projects/{DEMO_PROJECT_ID}/candidates"

    for suffix in ("pipeline", "zones", "template", "candidates", "export"):
        resp = tc.get(f"/projects/{DEMO_PROJECT_ID}/{suffix}")
        assert resp.status_code == 200
        assert "/static/htmx.min.js" in resp.text
        # Confirm no external CDN references
        assert "https://" not in resp.text
        assert "http://" not in resp.text

    htmx_js = tc.get("/static/htmx.min.js")
    assert htmx_js.status_code == 200
    assert len(htmx_js.content) > 20_000

    css = tc.get("/static/app.css")
    assert css.status_code == 200


def test_video_range_requests_and_frame_jpeg(client):
    tc, _ = client
    # Full fetch
    full = tc.get(f"/api/projects/{DEMO_PROJECT_ID}/video/0")
    assert full.status_code == 200
    assert full.headers["accept-ranges"] == "bytes"
    total_size = len(full.content)
    assert total_size > 2048

    # Partial range fetch
    partial = tc.get(f"/api/projects/{DEMO_PROJECT_ID}/video/0", headers={"Range": "bytes=0-1023"})
    assert partial.status_code == 206
    assert partial.headers["content-range"] == f"bytes 0-1023/{total_size}"
    assert len(partial.content) == 1024
    assert partial.content == full.content[:1024]

    # Out-of-range
    bad = tc.get(f"/api/projects/{DEMO_PROJECT_ID}/video/0", headers={"Range": f"bytes={total_size + 10}-"})
    assert bad.status_code == 416

    # PTS frame extraction
    frame = tc.get(f"/api/projects/{DEMO_PROJECT_ID}/frame?sec=6.1&width=320")
    assert frame.status_code == 200
    assert frame.headers["content-type"] == "image/jpeg"
    assert frame.content[:2] == b"\xff\xd8"


def test_candidate_review_adjust_and_bank_add(client):
    tc, projects_dir = client
    pdir = projects_dir / DEMO_PROJECT_ID

    # 1. Mark CYC-002 as OK
    resp = tc.post(f"/projects/{DEMO_PROJECT_ID}/candidates/CYC-002/review", data={"status": "ok"})
    assert resp.status_code == 200
    assert "確定 OK" in resp.text
    reviews = read_json(pdir / "reviews.json")
    assert reviews["CYC-002"]["status"] == "ok"

    # 2. Mark CYC-003 as NG
    resp_ng = tc.post(f"/projects/{DEMO_PROJECT_ID}/candidates/CYC-003/review", data={"status": "ng"})
    assert resp_ng.status_code == 200
    assert read_json(pdir / "reviews.json")["CYC-003"]["status"] == "ng"

    # 3. Adjust CYC-002 boundary by delta (+0.5 start, -0.5 end)
    before = next(c for c in read_json(pdir / "candidates.json")["candidates"] if c["cycle_id"] == "CYC-002")
    adj = tc.post(
        f"/projects/{DEMO_PROJECT_ID}/candidates/CYC-002/adjust",
        data={"delta_start": "0.5", "delta_end": "-0.5"},
    )
    assert adj.status_code == 200
    doc_after = read_json(pdir / "candidates.json")
    schemas.candidates(doc_after)
    after = next(c for c in doc_after["candidates"] if c["cycle_id"] == "CYC-002")
    assert after["start_sec"] == pytest.approx(before["start_sec"] + 0.5, abs=1e-3)
    assert after["end_sec"] == pytest.approx(before["end_sec"] - 0.5, abs=1e-3)

    # 4. Add CYC-002 to template_bank.json via tas-bank-add
    bank_resp = tc.post(
        f"/projects/{DEMO_PROJECT_ID}/candidates/CYC-002/bank-add",
        data={"template_id": "tpl_line_a_pos_02", "label": "positive"},
    )
    assert bank_resp.status_code == 200
    assert "追記しました" in bank_resp.text
    bank_doc = read_json(pdir / "template_bank.json")
    assert any(t["template_id"] == "tpl_line_a_pos_02" and t["label"] == "positive" for t in bank_doc["templates"])


def test_zones_and_template_save_validation(client):
    tc, projects_dir = client
    pdir = projects_dir / DEMO_PROJECT_ID

    zones = read_json(pdir / "zones.json")
    zones["zones"][0]["name"] = "主作業台 A1-改"
    ok_resp = tc.post(
        f"/projects/{DEMO_PROJECT_ID}/zones/save",
        data={"zones_payload": json.dumps(zones, ensure_ascii=False)},
    )
    assert ok_resp.status_code == 200
    assert read_json(pdir / "zones.json")["zones"][0]["name"] == "主作業台 A1-改"

    # Invalid zero-area polygon rejected
    zones["zones"][0]["polygon_norm"] = [[0.1, 0.1], [0.1, 0.1], [0.2, 0.2]]
    bad_resp = tc.post(
        f"/projects/{DEMO_PROJECT_ID}/zones/save",
        data={"zones_payload": json.dumps(zones, ensure_ascii=False)},
    )
    assert bad_resp.status_code == 422

    # Template save
    tpl_ok = tc.post(
        f"/projects/{DEMO_PROJECT_ID}/template/save",
        data={
            "template_id": "tpl_updated",
            "target_seat_zone_id": "bench",
            "start_sec": "6.0",
            "end_sec": "19.2",
            "min_ratio": "0.6",
            "max_ratio": "1.8",
            "start_event_text": "棚へ手を伸ばす",
            "end_event_text": "トレイへ配置完了",
            "landmarks_json": "[]",
        },
    )
    assert tpl_ok.status_code == 200
    saved_tpl = read_json(pdir / "template.json")
    schemas.template(saved_tpl)
    assert saved_tpl["template_id"] == "tpl_updated"

    # Invalid template (end <= start)
    tpl_bad = tc.post(
        f"/projects/{DEMO_PROJECT_ID}/template/save",
        data={
            "template_id": "tpl_bad",
            "target_seat_zone_id": "bench",
            "start_sec": "20.0",
            "end_sec": "10.0",
            "min_ratio": "0.6",
            "max_ratio": "1.8",
            "start_event_text": "start",
            "end_event_text": "end",
            "landmarks_json": "[]",
        },
    )
    assert tpl_bad.status_code == 422


def test_export_and_evaluate_endpoints(client):
    tc, projects_dir = client

    # CSV download (all & only_ok)
    csv_all = tc.get(f"/projects/{DEMO_PROJECT_ID}/export/candidates.csv")
    assert csv_all.status_code == 200
    assert csv_all.content.startswith(b"\xef\xbb\xbf")
    rows_all = list(csv.DictReader(io.StringIO(csv_all.content.decode("utf-8-sig"))))
    assert len(rows_all) == 4

    csv_ok = tc.get(f"/projects/{DEMO_PROJECT_ID}/export/candidates.csv?only_ok=1")
    assert csv_ok.status_code == 200
    rows_ok = list(csv.DictReader(io.StringIO(csv_ok.content.decode("utf-8-sig"))))
    assert len(rows_ok) == 1
    assert rows_ok[0]["cycle_id"] == "CYC-001"

    # JSON download
    js = tc.get(f"/projects/{DEMO_PROJECT_ID}/export/candidates.json")
    assert js.status_code == 200
    parsed = js.json()
    assert parsed["run_id"] == DEMO_PROJECT_ID
    assert len(parsed["candidates"]) == 4

    # Evaluate via project ground_truth.csv path
    ev_path = tc.post(
        f"/projects/{DEMO_PROJECT_ID}/evaluate",
        data={"truth_path": "ground_truth.csv", "tiou_threshold": "0.5"},
    )
    assert ev_path.status_code == 200
    assert "100.0%" in ev_path.text
    assert "0 件" in ev_path.text

    # Evaluate via uploaded CSV
    csv_bytes = b"cycle_id,start_sec,end_sec\nGT-A,6.0,19.2\nGT-B,24.5,37.0\n"
    ev_up = tc.post(
        f"/projects/{DEMO_PROJECT_ID}/evaluate",
        data={"tiou_threshold": "0.5"},
        files={"truth_file": ("custom_gt.csv", csv_bytes, "text/csv")},
    )
    assert ev_up.status_code == 200
    assert "2 / 2 一致" in ev_up.text
    assert "2 件" in ev_up.text  # 2 FP


def test_create_project_and_run_ingest_step(client):
    tc, projects_dir = client
    demo_video = projects_dir / DEMO_PROJECT_ID / "videos" / "demo_cam01.mp4"

    create = tc.post(
        "/projects",
        data={
            "project_id": "custom_run_01",
            "name": "テスト新規ライン",
            "video_paths_text": str(demo_video),
        },
        follow_redirects=False,
    )
    assert create.status_code == 303
    assert create.headers["location"] == "/projects/custom_run_01/pipeline"

    # Trigger ingest CLI via thin UI runner
    run_resp = tc.post("/projects/custom_run_01/pipeline/run", data={"step": "ingest"})
    assert run_resp.status_code == 200

    # Poll until finished
    deadline = time.time() + 15.0
    status_html = ""
    while time.time() < deadline:
        poll = tc.get("/projects/custom_run_01/pipeline/status")
        assert poll.status_code == 200
        status_html = poll.text
        if "完了 (" in status_html or "エラー終了" in status_html:
            break
        time.sleep(0.2)

    assert "完了 (" in status_html
    tl = read_json(projects_dir / "custom_run_01" / "timeline.json")
    schemas.timeline(tl)
