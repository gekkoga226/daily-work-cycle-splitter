"""FastAPI + htmx local web application for tas-proto (Phase 4)."""
import argparse
import csv
import io
import json
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .. import schemas
from ..evaluate import evaluate_files, evaluate_intervals, load_truth_csv
from ..files import read_json, write_json
from .demo import DEMO_PROJECT_ID, ensure_demo_project
from .media import extract_frame_jpeg, locate_timeline_sec, stream_video_response
from .project_store import (
    add_candidate_to_bank,
    adjust_candidate_boundary,
    artifact_summary,
    create_project,
    list_projects,
    load_candidates,
    load_meta,
    load_optional_json,
    load_reviews,
    project_dir,
    save_meta,
    update_review_status,
)
from .runner import PipelineRunner

FLAG_LABELS = {
    "worker_handover": "作業者交代",
    "negative_overlap": "負例重複",
    "start_unresolved": "開始未解決",
    "end_unresolved": "終了未解決",
}

ROLE_LABELS = {
    "workstation": "主作業台 (workstation)",
    "shelf": "部品棚 (shelf)",
    "output": "完成品置場 (output)",
    "aisle": "通路 (aisle)",
    "other": "その他 (other)",
}

STRIP_OFFSETS = (-2.0, -1.0, 0.0, 1.0, 2.0)


def _format_hms(sec):
    sec = max(0.0, float(sec))
    tenths = round(sec * 10)
    return f"{tenths // 36000:02d}:{tenths // 600 % 60:02d}:{tenths // 10 % 60:02d}.{tenths % 10}"


def _video_segments_info(timeline_doc):
    if not timeline_doc:
        return []
    out = []
    for idx, seg in enumerate(timeline_doc.get("segments", [])):
        out.append({
            "index": idx,
            "path": seg["path"],
            "name": Path(seg["path"]).name,
            "start_sec": round(float(seg["start_sec"]), 3),
            "duration_sec": round(float(seg["duration_sec"]), 3),
            "end_sec": round(float(seg["start_sec"]) + float(seg["duration_sec"]), 3),
            "width": seg["width"],
            "height": seg["height"],
        })
    return out


def _enrich_candidates(cand_doc, reviews, sort_by="confidence_asc", filter_by="all"):
    if not cand_doc:
        return []
    enriched = []
    for row in cand_doc["candidates"]:
        rev = reviews.get(row["cycle_id"], {})
        status = rev.get("status", "pending")
        item = {
            **row,
            "review_status": status,
            "review_note": rev.get("note", ""),
            "bank_added": bool(rev.get("bank_added", False)),
            "bank_template_id": rev.get("bank_template_id", ""),
            "bank_label": rev.get("bank_label", ""),
            "flag_badges": [{"code": f, "label": FLAG_LABELS.get(f, f)} for f in row.get("flags", [])],
        }
        enriched.append(item)

    if filter_by == "review":
        enriched = [c for c in enriched if c["triage_level"] == "review" or c["review_status"] == "pending"]
    elif filter_by == "ok":
        enriched = [c for c in enriched if c["review_status"] == "ok"]
    elif filter_by == "ng":
        enriched = [c for c in enriched if c["review_status"] == "ng"]

    if sort_by == "confidence_desc":
        enriched.sort(key=lambda c: (-c["confidence"], c["start_sec"]))
    elif sort_by == "time":
        enriched.sort(key=lambda c: c["start_sec"])
    else:
        # Default: review-priority / ascending confidence so uncertain candidates surface first
        enriched.sort(key=lambda c: (0 if c["triage_level"] == "review" else 1, c["confidence"], c["start_sec"]))
    return enriched


def _candidate_detail_context(pdir, project_id, cand_doc, reviews, cycle_id, timeline_doc):
    if not cand_doc or not cand_doc["candidates"]:
        return None
    row = next((c for c in cand_doc["candidates"] if c["cycle_id"] == cycle_id), None)
    if row is None:
        row = cand_doc["candidates"][0]
    rev = reviews.get(row["cycle_id"], {})
    duration_limit = float(timeline_doc["duration_sec"]) if timeline_doc else max(row["end_sec"] + 5.0, 1.0)

    def build_strip(anchor_sec):
        frames = []
        for off in STRIP_OFFSETS:
            t = max(0.0, min(round(anchor_sec + off, 2), round(duration_limit, 2)))
            frames.append({
                "offset": off,
                "offset_label": "0s" if off == 0 else f"{off:+.0f}s",
                "sec": t,
                "hms": _format_hms(t),
                "is_center": off == 0.0,
            })
        return frames

    start_seg_idx, _, start_local = locate_timeline_sec(timeline_doc, row["start_sec"]) if timeline_doc else (0, None, row["start_sec"])
    end_seg_idx, _, end_local = locate_timeline_sec(timeline_doc, row["end_sec"]) if timeline_doc else (0, None, row["end_sec"])
    bank_doc = load_optional_json(Path(pdir) / "template_bank.json")
    bank_count = len(bank_doc.get("templates", [])) if bank_doc else 0

    return {
        "project_id": project_id,
        "candidate": {
            **row,
            "review_status": rev.get("status", "pending"),
            "review_note": rev.get("note", ""),
            "bank_added": bool(rev.get("bank_added", False)),
            "bank_template_id": rev.get("bank_template_id", ""),
            "bank_label": rev.get("bank_label", ""),
            "flag_badges": [{"code": f, "label": FLAG_LABELS.get(f, f)} for f in row.get("flags", [])],
        },
        "stage": cand_doc["stage"],
        "start_strip": build_strip(row["start_sec"]),
        "end_strip": build_strip(row["end_sec"]),
        "has_video": bool(timeline_doc and timeline_doc.get("segments")),
        "start_seg_idx": start_seg_idx,
        "start_local_sec": round(start_local, 2),
        "end_seg_idx": end_seg_idx,
        "end_local_sec": round(end_local, 2),
        "duration_limit": round(duration_limit, 2),
        "bank_count": bank_count,
        "suggested_bank_id": f"{row['template_id']}_{row['cycle_id'].lower().replace('-', '_')}",
    }


def _review_counts(cand_doc, reviews):
    if not cand_doc:
        return {"total": 0, "ok": 0, "ng": 0, "pending": 0, "review_triage": 0}
    rows = cand_doc["candidates"]
    ok = sum(1 for r in rows if reviews.get(r["cycle_id"], {}).get("status") == "ok")
    ng = sum(1 for r in rows if reviews.get(r["cycle_id"], {}).get("status") == "ng")
    pending = len(rows) - ok - ng
    review_triage = sum(1 for r in rows if r["triage_level"] == "review")
    return {"total": len(rows), "ok": ok, "ng": ng, "pending": pending, "review_triage": review_triage}


def create_app(*, projects_dir=None, models_dir=None, cache_dir=None, auto_demo=True):
    """Build and configure the FastAPI application."""
    base_dir = Path(__file__).resolve().parent
    projects_root = Path(projects_dir or (Path.cwd() / "runs" / "ui_projects")).resolve()
    projects_root.mkdir(parents=True, exist_ok=True)
    models_path = Path(models_dir or os.environ.get("TAS_MODELS_DIR", Path.cwd() / "models")).resolve()
    cache_path = Path(cache_dir or os.environ.get("TAS_CACHE_DIR", Path.cwd() / ".cache")).resolve()
    os.environ.setdefault("TAS_CACHE_DIR", str(cache_path))

    if auto_demo:
        ensure_demo_project(projects_root)

    app = FastAPI(title="tas-proto ローカル作業UI", docs_url=None, redoc_url=None)
    app.state.projects_root = projects_root
    app.state.models_dir = models_path
    app.state.cache_dir = cache_path
    app.state.runner = PipelineRunner(models_path, cache_path)

    templates = Jinja2Templates(directory=str(base_dir / "templates"))
    app.mount("/static", StaticFiles(directory=str(base_dir / "static")), name="static")

    def base_context(request: Request, project_id: str, active_tab: str):
        pdir = project_dir(projects_root, project_id)
        if not pdir.is_dir():
            raise HTTPException(status_code=404, detail=f"プロジェクト '{project_id}' が見つかりません")
        meta = load_meta(pdir)
        return pdir, {
            "request": request,
            "project_id": project_id,
            "project": meta,
            "projects": list_projects(projects_root),
            "active_tab": active_tab,
        }

    # --- Entry & Project Creation ---

    @app.get("/", response_class=HTMLResponse)
    def root_redirect():
        projects = list_projects(projects_root)
        if any(p["project_id"] == DEMO_PROJECT_ID for p in projects):
            return RedirectResponse(url=f"/projects/{DEMO_PROJECT_ID}/candidates", status_code=302)
        if projects:
            return RedirectResponse(url=f"/projects/{projects[0]['project_id']}/candidates", status_code=302)
        ensure_demo_project(projects_root)
        return RedirectResponse(url=f"/projects/{DEMO_PROJECT_ID}/candidates", status_code=302)

    @app.post("/projects")
    def create_project_route(
        project_id: str = Form(...),
        name: str = Form(""),
        video_paths_text: str = Form(""),
    ):
        paths = [line.strip() for line in video_paths_text.splitlines() if line.strip()]
        try:
            create_project(projects_root, project_id.strip(), name.strip(), paths)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RedirectResponse(url=f"/projects/{project_id.strip()}/pipeline", status_code=303)

    # --- Screen 1: Video Registration & Pipeline Execution ---

    @app.get("/projects/{project_id}/pipeline", response_class=HTMLResponse)
    def pipeline_page(request: Request, project_id: str, notice: str = ""):
        pdir, ctx = base_context(request, project_id, "pipeline")
        timeline = load_optional_json(pdir / "timeline.json")
        zones = load_optional_json(pdir / "zones.json")
        job = app.state.runner.get_state(project_id)
        ctx.update({
            "notice": notice,
            "artifacts": artifact_summary(pdir),
            "job": job,
            "timeline": timeline,
            "workstations": [z["zone_id"] for z in (zones or {}).get("zones", []) if z.get("role") == "workstation"],
            "models_dir": str(models_path),
            "models_ready": (models_path / "yolox_m_coco.onnx").is_file() and (models_path / "rtmpose_m_body7_256x192.onnx").is_file(),
        })
        return templates.TemplateResponse(request, "pipeline.html", ctx)

    @app.post("/projects/{project_id}/config")
    def save_config_route(
        project_id: str,
        name: str = Form(...),
        video_paths_text: str = Form(""),
        seat_zone_id: str = Form("bench"),
        ingest_fps: float = Form(2.0),
        refine_fps: int = Form(10),
        refine_radius: float = Form(12.0),
    ):
        pdir = project_dir(projects_root, project_id)
        if not pdir.is_dir():
            raise HTTPException(status_code=404, detail="プロジェクトが見つかりません")
        meta = load_meta(pdir)
        meta["name"] = name.strip() or project_id
        meta["video_paths"] = [line.strip() for line in video_paths_text.splitlines() if line.strip()]
        meta["seat_zone_id"] = seat_zone_id.strip() or "bench"
        meta["ingest_fps"] = max(0.5, min(float(ingest_fps), 30.0))
        meta["refine_fps"] = max(5, min(int(refine_fps), 10))
        meta["refine_radius"] = max(1.0, min(float(refine_radius), 60.0))
        save_meta(pdir, meta)
        return RedirectResponse(url=f"/projects/{project_id}/pipeline?notice=saved", status_code=303)

    @app.post("/projects/{project_id}/pipeline/run", response_class=HTMLResponse)
    def run_pipeline_route(request: Request, project_id: str, step: str = Form(...)):
        pdir, ctx = base_context(request, project_id, "pipeline")
        error_msg = ""
        try:
            app.state.runner.start(project_id, pdir, step)
        except (ValueError, RuntimeError) as exc:
            error_msg = str(exc)
        job = app.state.runner.get_state(project_id)
        ctx.update({
            "artifacts": artifact_summary(pdir),
            "job": job,
            "error_msg": error_msg,
        })
        return templates.TemplateResponse(request, "partials/pipeline_status.html", ctx)

    @app.get("/projects/{project_id}/pipeline/status", response_class=HTMLResponse)
    def pipeline_status_route(request: Request, project_id: str):
        pdir, ctx = base_context(request, project_id, "pipeline")
        ctx.update({
            "artifacts": artifact_summary(pdir),
            "job": app.state.runner.get_state(project_id),
            "error_msg": "",
        })
        return templates.TemplateResponse(request, "partials/pipeline_status.html", ctx)

    # --- Screen 2: Zone Drawing ---

    @app.get("/projects/{project_id}/zones", response_class=HTMLResponse)
    def zones_page(request: Request, project_id: str, sec: float = Query(10.0, ge=0.0)):
        pdir, ctx = base_context(request, project_id, "zones")
        timeline = load_optional_json(pdir / "timeline.json")
        zones_doc = load_optional_json(pdir / "zones.json")
        width, height = (1920, 1080)
        duration = 0.0
        if timeline and timeline.get("segments"):
            seg0 = timeline["segments"][0]
            width, height = int(seg0["width"]), int(seg0["height"])
            duration = float(timeline["duration_sec"])
        if zones_doc is None:
            zones_doc = {
                "schema_version": "1.0",
                "camera_id": project_id,
                "reference_resolution": [width, height],
                "anchor_point_rule": "hip_or_ankle_midpoint",
                "zones": [
                    {
                        "zone_id": "workstation_main",
                        "name": "主作業台",
                        "role": "workstation",
                        "priority": 1,
                        "min_dwell_sec": 2.0,
                        "polygon_norm": [[0.25, 0.40], [0.75, 0.40], [0.75, 0.88], [0.25, 0.88]],
                    }
                ],
            }
        sample_sec = min(sec, duration) if duration > 0 else 0.0
        ctx.update({
            "zones_doc": zones_doc,
            "zones_json_str": json.dumps(zones_doc, ensure_ascii=False, indent=2),
            "has_video": bool(timeline and timeline.get("segments")),
            "duration_sec": round(duration, 2),
            "sample_sec": round(sample_sec, 2),
            "role_labels": ROLE_LABELS,
        })
        return templates.TemplateResponse(request, "zones.html", ctx)

    @app.post("/projects/{project_id}/zones/save", response_class=HTMLResponse)
    def save_zones_route(request: Request, project_id: str, zones_payload: str = Form(...)):
        pdir = project_dir(projects_root, project_id)
        if not pdir.is_dir():
            raise HTTPException(status_code=404, detail="プロジェクトが見つかりません")
        try:
            doc = json.loads(zones_payload)
            schemas.zones(doc)
            write_json(pdir / "zones.json", doc, indent=2)
            # Keep default workstation seat_zone_id in sync if needed
            meta = load_meta(pdir)
            ws = [z["zone_id"] for z in doc["zones"] if z["role"] == "workstation"]
            if ws and meta.get("seat_zone_id") not in ws:
                meta["seat_zone_id"] = ws[0]
                save_meta(pdir, meta)
            return HTMLResponse(
                f'<div class="status-banner is-ok">zones.json を保存しました（有効ゾーン {len(doc["zones"])} 件・スキーマ検証合格）。</div>'
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            return HTMLResponse(
                f'<div class="status-banner is-error">保存できませんでした: {exc}</div>',
                status_code=422,
            )

    # --- Screen 3: Template Cycle Specification ---

    @app.get("/projects/{project_id}/template", response_class=HTMLResponse)
    def template_page(request: Request, project_id: str):
        pdir, ctx = base_context(request, project_id, "template")
        timeline = load_optional_json(pdir / "timeline.json")
        zones_doc = load_optional_json(pdir / "zones.json")
        template_doc = load_optional_json(pdir / "template.json")
        workstations = [z["zone_id"] for z in (zones_doc or {}).get("zones", []) if z.get("role") == "workstation"]
        default_seat = workstations[0] if workstations else load_meta(pdir).get("seat_zone_id", "bench")
        if template_doc is None:
            template_doc = {
                "schema_version": "1.0",
                "template_id": f"tpl_{project_id}",
                "target_seat_zone_id": default_seat,
                "source_video_run": project_id,
                "start_sec": 0.0,
                "end_sec": min(15.0, float(timeline["duration_sec"])) if timeline else 15.0,
                "duration_sec": min(15.0, float(timeline["duration_sec"])) if timeline else 15.0,
                "duration_bounds_ratio": [0.6, 1.8],
                "boundary_definition": {
                    "start_event_text": "サイクル開始の基準動作を記入",
                    "end_event_text": "サイクル終了の基準動作を記入",
                    "start_ref_images": ["start_m1.jpg", "start_0.jpg", "start_p1.jpg"],
                    "end_ref_images": ["end_m1.jpg", "end_0.jpg", "end_p1.jpg"],
                },
                "landmarks": [],
                "negative_examples": [],
            }
        segments = _video_segments_info(timeline)
        ctx.update({
            "template_doc": template_doc,
            "segments": segments,
            "segments_json": json.dumps(segments, ensure_ascii=False),
            "duration_sec": round(float(timeline["duration_sec"]), 2) if timeline else 0.0,
            "workstations": workstations or [default_seat],
            "landmarks_json": json.dumps(template_doc.get("landmarks", []), ensure_ascii=False, indent=2),
        })
        return templates.TemplateResponse(request, "template.html", ctx)

    @app.post("/projects/{project_id}/template/save", response_class=HTMLResponse)
    def save_template_route(
        project_id: str,
        template_id: str = Form(...),
        target_seat_zone_id: str = Form(...),
        start_sec: float = Form(...),
        end_sec: float = Form(...),
        min_ratio: float = Form(0.6),
        max_ratio: float = Form(1.8),
        start_event_text: str = Form(...),
        end_event_text: str = Form(...),
        landmarks_json: str = Form("[]"),
    ):
        pdir = project_dir(projects_root, project_id)
        if not pdir.is_dir():
            raise HTTPException(status_code=404, detail="プロジェクトが見つかりません")
        try:
            start_val = round(float(start_sec), 3)
            end_val = round(float(end_sec), 3)
            dur_val = round(end_val - start_val, 3)
            landmarks = json.loads(landmarks_json.strip() or "[]")
            doc = {
                "schema_version": "1.0",
                "template_id": template_id.strip(),
                "target_seat_zone_id": target_seat_zone_id.strip(),
                "source_video_run": project_id,
                "start_sec": start_val,
                "end_sec": end_val,
                "duration_sec": dur_val,
                "duration_bounds_ratio": [round(float(min_ratio), 3), round(float(max_ratio), 3)],
                "boundary_definition": {
                    "start_event_text": start_event_text.strip(),
                    "end_event_text": end_event_text.strip(),
                    "start_ref_images": [
                        f"frame_{max(0.0, start_val - 1.0):.1f}s.jpg",
                        f"frame_{start_val:.1f}s.jpg",
                        f"frame_{start_val + 1.0:.1f}s.jpg",
                    ],
                    "end_ref_images": [
                        f"frame_{max(0.0, end_val - 1.0):.1f}s.jpg",
                        f"frame_{end_val:.1f}s.jpg",
                        f"frame_{end_val + 1.0:.1f}s.jpg",
                    ],
                },
                "landmarks": landmarks,
                "negative_examples": [],
            }
            schemas.template(doc)
            write_json(pdir / "template.json", doc, indent=2)
            return HTMLResponse(
                f'<div class="status-banner is-ok">template.json を保存しました（{_format_hms(start_val)} 〜 {_format_hms(end_val)}、尺 {dur_val:.1f} 秒）。</div>'
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            return HTMLResponse(
                f'<div class="status-banner is-error">template.json の検証に失敗しました: {exc}</div>',
                status_code=422,
            )

    # --- Screen 4: Candidate Review ---

    @app.get("/projects/{project_id}/candidates", response_class=HTMLResponse)
    def candidates_page(
        request: Request,
        project_id: str,
        selected: str = "",
        sort: str = "confidence_asc",
        filter_by: str = "all",
    ):
        pdir, ctx = base_context(request, project_id, "candidates")
        _, cand_doc = load_candidates(pdir)
        reviews = load_reviews(pdir)
        timeline = load_optional_json(pdir / "timeline.json")
        items = _enrich_candidates(cand_doc, reviews, sort_by=sort, filter_by=filter_by)
        chosen_id = selected or (items[0]["cycle_id"] if items else "")
        detail = _candidate_detail_context(pdir, project_id, cand_doc, reviews, chosen_id, timeline)
        ctx.update({
            "cand_doc": cand_doc,
            "items": items,
            "selected_id": detail["candidate"]["cycle_id"] if detail else "",
            "detail": detail,
            "counts": _review_counts(cand_doc, reviews),
            "sort": sort,
            "filter_by": filter_by,
            "duration_sec": round(float(timeline["duration_sec"]), 2) if timeline else 0.0,
        })
        return templates.TemplateResponse(request, "candidates.html", ctx)

    @app.get("/projects/{project_id}/candidates/{cycle_id}/detail", response_class=HTMLResponse)
    def candidate_detail_partial(request: Request, project_id: str, cycle_id: str):
        pdir = project_dir(projects_root, project_id)
        if not pdir.is_dir():
            raise HTTPException(status_code=404, detail="プロジェクトが見つかりません")
        _, cand_doc = load_candidates(pdir)
        reviews = load_reviews(pdir)
        timeline = load_optional_json(pdir / "timeline.json")
        detail = _candidate_detail_context(pdir, project_id, cand_doc, reviews, cycle_id, timeline)
        if detail is None:
            raise HTTPException(status_code=404, detail="候補が見つかりません")
        return templates.TemplateResponse(
            request,
            "partials/candidate_detail.html",
            {"request": request, "detail": detail, "flash_msg": "", "flash_kind": ""},
        )

    @app.post("/projects/{project_id}/candidates/{cycle_id}/review", response_class=HTMLResponse)
    def review_candidate_route(
        request: Request,
        project_id: str,
        cycle_id: str,
        status: str = Form(...),
        note: str | None = Form(None),
    ):
        pdir = project_dir(projects_root, project_id)
        try:
            update_review_status(pdir, cycle_id, status, note)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _, cand_doc = load_candidates(pdir)
        reviews = load_reviews(pdir)
        timeline = load_optional_json(pdir / "timeline.json")
        detail = _candidate_detail_context(pdir, project_id, cand_doc, reviews, cycle_id, timeline)
        counts = _review_counts(cand_doc, reviews)
        label = {"ok": "OK（正例確定）", "ng": "NG（除外・負例）", "pending": "未確認"}.get(status, status)
        return templates.TemplateResponse(
            request,
            "partials/candidate_detail.html",
            {
                "request": request,
                "detail": detail,
                "counts": counts,
                "oob_update": True,
                "flash_msg": f"{cycle_id} を「{label}」として保存しました。",
                "flash_kind": "ok" if status == "ok" else ("error" if status == "ng" else "info"),
            },
        )

    @app.post("/projects/{project_id}/candidates/{cycle_id}/adjust", response_class=HTMLResponse)
    def adjust_candidate_route(
        request: Request,
        project_id: str,
        cycle_id: str,
        start_sec: float | None = Form(None),
        end_sec: float | None = Form(None),
        delta_start: float = Form(0.0),
        delta_end: float = Form(0.0),
    ):
        pdir = project_dir(projects_root, project_id)
        _, cand_doc = load_candidates(pdir)
        if cand_doc is None:
            raise HTTPException(status_code=404, detail="候補が見つかりません")
        current = next((c for c in cand_doc["candidates"] if c["cycle_id"] == cycle_id), None)
        if current is None:
            raise HTTPException(status_code=404, detail="候補が見つかりません")
        new_start = (current["start_sec"] if start_sec is None else float(start_sec)) + float(delta_start)
        new_end = (current["end_sec"] if end_sec is None else float(end_sec)) + float(delta_end)
        new_start = max(0.0, round(new_start, 3))
        new_end = round(new_end, 3)
        flash_kind = "ok"
        try:
            updated = adjust_candidate_boundary(pdir, cycle_id, new_start, new_end)
            flash_msg = (
                f"{cycle_id} の境界を {updated['start_hms']} 〜 {updated['end_hms']}"
                f"（尺 {updated['duration_sec']:.2f} 秒）へ更新しました。"
            )
        except ValueError as exc:
            flash_kind = "error"
            flash_msg = f"時刻調整できませんでした: {exc}"
        _, cand_doc = load_candidates(pdir)
        reviews = load_reviews(pdir)
        timeline = load_optional_json(pdir / "timeline.json")
        detail = _candidate_detail_context(pdir, project_id, cand_doc, reviews, cycle_id, timeline)
        counts = _review_counts(cand_doc, reviews)
        return templates.TemplateResponse(
            request,
            "partials/candidate_detail.html",
            {
                "request": request,
                "detail": detail,
                "counts": counts,
                "oob_update": True,
                "flash_msg": flash_msg,
                "flash_kind": flash_kind,
            },
        )

    @app.post("/projects/{project_id}/candidates/{cycle_id}/bank-add", response_class=HTMLResponse)
    def bank_add_route(
        request: Request,
        project_id: str,
        cycle_id: str,
        template_id: str = Form(...),
        label: str = Form("positive"),
    ):
        pdir = project_dir(projects_root, project_id)
        flash_kind = "ok"
        try:
            entry = add_candidate_to_bank(pdir, cycle_id, template_id, label)
            jp_label = "正例 (positive)" if label == "positive" else "負例 (negative)"
            flash_msg = f"手本バンクへ「{entry['bank_template_id']}」（{jp_label}）を追記しました。"
        except (ValueError, KeyError, FileNotFoundError) as exc:
            flash_kind = "error"
            flash_msg = f"手本バンクへの追記に失敗しました: {exc}"
        _, cand_doc = load_candidates(pdir)
        reviews = load_reviews(pdir)
        timeline = load_optional_json(pdir / "timeline.json")
        detail = _candidate_detail_context(pdir, project_id, cand_doc, reviews, cycle_id, timeline)
        counts = _review_counts(cand_doc, reviews)
        return templates.TemplateResponse(
            request,
            "partials/candidate_detail.html",
            {
                "request": request,
                "detail": detail,
                "counts": counts,
                "oob_update": True,
                "flash_msg": flash_msg,
                "flash_kind": flash_kind,
            },
        )

    # --- Screen 5: Export & Accuracy Evaluation ---

    @app.get("/projects/{project_id}/export", response_class=HTMLResponse)
    def export_page(request: Request, project_id: str):
        pdir, ctx = base_context(request, project_id, "export")
        _, cand_doc = load_candidates(pdir)
        reviews = load_reviews(pdir)
        items = _enrich_candidates(cand_doc, reviews, sort_by="time", filter_by="all")
        default_truth = pdir / "ground_truth.csv"
        eval_result = None
        if cand_doc and default_truth.is_file():
            eval_result = evaluate_intervals(cand_doc["candidates"], load_truth_csv(default_truth), tiou_threshold=0.5)
        ctx.update({
            "cand_doc": cand_doc,
            "items": items,
            "counts": _review_counts(cand_doc, reviews),
            "default_truth_path": str(default_truth) if default_truth.is_file() else "",
            "eval_result": eval_result,
            "eval_error": "",
            "tiou_threshold": 0.5,
            "exclude_ng": False,
        })
        return templates.TemplateResponse(request, "export.html", ctx)

    @app.get("/projects/{project_id}/export/candidates.csv")
    def download_csv(project_id: str, only_ok: bool = Query(False)):
        pdir = project_dir(projects_root, project_id)
        _, cand_doc = load_candidates(pdir)
        if cand_doc is None:
            raise HTTPException(status_code=404, detail="候補ファイルがありません")
        reviews = load_reviews(pdir)
        rows = cand_doc["candidates"]
        if only_ok:
            rows = [r for r in rows if reviews.get(r["cycle_id"], {}).get("status") == "ok"]
        buf = io.StringIO()
        columns = [
            "cycle_id", "template_id", "start_sec", "end_sec", "duration_sec",
            "start_hms", "end_hms", "confidence", "triage_level",
            "coarse_start_sec", "coarse_end_sec", "boundary_refined",
            "start_margin_score", "end_margin_score", "flags", "review_status", "review_note",
        ]
        writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            rev = reviews.get(r["cycle_id"], {})
            writer.writerow({
                **r,
                "flags": json.dumps(r["flags"], ensure_ascii=False),
                "review_status": rev.get("status", "pending"),
                "review_note": rev.get("note", ""),
            })
        payload = ("\ufeff" + buf.getvalue()).encode("utf-8")
        suffix = "_ok" if only_ok else ""
        return Response(
            content=payload,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{project_id}_candidates{suffix}.csv"'},
        )

    @app.get("/projects/{project_id}/export/candidates.json")
    def download_json(project_id: str):
        pdir = project_dir(projects_root, project_id)
        _, cand_doc = load_candidates(pdir)
        if cand_doc is None:
            raise HTTPException(status_code=404, detail="候補ファイルがありません")
        reviews = load_reviews(pdir)
        exported = {**cand_doc, "reviews": reviews}
        payload = json.dumps(exported, ensure_ascii=False, indent=2).encode("utf-8")
        return Response(
            content=payload,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{project_id}_candidates.json"'},
        )

    @app.post("/projects/{project_id}/evaluate", response_class=HTMLResponse)
    async def evaluate_route(
        request: Request,
        project_id: str,
        truth_path: str = Form(""),
        tiou_threshold: float = Form(0.5),
        exclude_ng: bool = Form(False),
        truth_file: UploadFile | None = File(None),
    ):
        pdir = project_dir(projects_root, project_id)
        cand_path, cand_doc = load_candidates(pdir)
        reviews = load_reviews(pdir)
        eval_result = None
        eval_error = ""
        try:
            if cand_path is None or cand_doc is None:
                raise ValueError("評価対象の candidates.json がありません。")
            rows = cand_doc["candidates"]
            if exclude_ng:
                rows = [r for r in rows if reviews.get(r["cycle_id"], {}).get("status") != "ng"]

            if truth_file is not None and truth_file.filename:
                raw_bytes = await truth_file.read()
                tmp_csv = cache_path / "tmp" / f"eval_{project_id}.csv"
                tmp_csv.parent.mkdir(parents=True, exist_ok=True)
                try:
                    tmp_csv.write_bytes(raw_bytes)
                    truth_rows = load_truth_csv(tmp_csv)
                finally:
                    tmp_csv.unlink(missing_ok=True)
            else:
                path_text = truth_path.strip()
                if not path_text:
                    raise ValueError("正解CSVファイルをアップロードするか、ローカルパスを指定してください。")
                resolved = Path(path_text)
                if not resolved.is_absolute():
                    resolved = (pdir / resolved).resolve()
                if not resolved.is_file():
                    raise ValueError(f"正解CSVが見つかりません: {resolved}")
                truth_rows = load_truth_csv(resolved)

            eval_result = evaluate_intervals(rows, truth_rows, tiou_threshold=float(tiou_threshold))
        except (ValueError, OSError) as exc:
            eval_error = str(exc)

        return templates.TemplateResponse(
            request,
            "partials/evaluate_result.html",
            {
                "request": request,
                "eval_result": eval_result,
                "eval_error": eval_error,
                "tiou_threshold": tiou_threshold,
                "exclude_ng": exclude_ng,
            },
        )

    # --- Media Streaming (Range Requests) & Frame Extraction ---

    @app.get("/api/projects/{project_id}/video/{seg_idx}")
    def video_segment_route(request: Request, project_id: str, seg_idx: int):
        pdir = project_dir(projects_root, project_id)
        timeline = load_optional_json(pdir / "timeline.json")
        if not timeline or not timeline.get("segments"):
            raise HTTPException(status_code=404, detail="timeline.json が見つかりません")
        segments = timeline["segments"]
        if seg_idx < 0 or seg_idx >= len(segments):
            raise HTTPException(status_code=404, detail="指定された動画セグメントが存在しません")
        video_path = (pdir / segments[seg_idx]["path"]).resolve()
        return stream_video_response(video_path, request)

    @app.get("/api/projects/{project_id}/frame")
    def frame_image_route(
        project_id: str,
        sec: float = Query(0.0, ge=0.0),
        width: int = Query(480, ge=120, le=1280),
    ):
        pdir = project_dir(projects_root, project_id)
        timeline = load_optional_json(pdir / "timeline.json")
        if not timeline or not timeline.get("segments"):
            raise HTTPException(status_code=404, detail="timeline.json が見つかりません")
        try:
            jpeg = extract_frame_jpeg(pdir, timeline, sec, width=width)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "max-age=60"})

    return app


def main():
    parser = argparse.ArgumentParser(description="Start the tas-proto local web UI (localhost only)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    parser.add_argument("--projects-dir", type=Path, default=Path("runs/ui_projects"))
    parser.add_argument("--models-dir", type=Path, default=Path(os.environ.get("TAS_MODELS_DIR", "models")))
    parser.add_argument("--cache-dir", type=Path, default=Path(os.environ.get("TAS_CACHE_DIR", ".cache")))
    parser.add_argument("--no-demo", action="store_true", help="Do not auto-generate synthetic demo project")
    args = parser.parse_args()

    import uvicorn

    app = create_app(
        projects_dir=args.projects_dir,
        models_dir=args.models_dir,
        cache_dir=args.cache_dir,
        auto_demo=not args.no_demo,
    )
    print(f"tas-proto UI: http://{args.host}:{args.port}/ (projects: {args.projects_dir.resolve()})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
