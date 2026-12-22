"""Project directory storage, artifact readers, and review/candidate mutations."""
import re
from pathlib import Path

from .. import schemas
from ..files import read_json, write_json
from ..tas_bank_add import add as bank_add
from ..tas_match import interval_fields
from .demo import write_candidates_csv

PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_project_id(project_id):
    if not project_id or not PROJECT_ID_RE.match(project_id):
        raise ValueError("プロジェクトIDは英数字・ハイフン・アンダースコア（1〜64文字）で指定してください")
    return project_id


def project_dir(projects_root, project_id):
    validate_project_id(project_id)
    root = Path(projects_root).resolve()
    target = (root / project_id).resolve()
    if root not in target.parents:
        raise ValueError("不正なプロジェクトパスです")
    return target


def list_projects(projects_root):
    root = Path(projects_root)
    if not root.exists():
        return []
    items = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or not PROJECT_ID_RE.match(child.name):
            continue
        meta_path = child / "project.json"
        if meta_path.is_file():
            meta = read_json(meta_path)
        else:
            meta = {"project_id": child.name, "name": child.name, "is_demo": False}
        items.append({
            "project_id": child.name,
            "name": meta.get("name") or child.name,
            "is_demo": bool(meta.get("is_demo", False)),
            "has_timeline": (child / "timeline.json").is_file(),
            "has_zones": (child / "zones.json").is_file(),
            "has_states": (child / "seat_states.parquet").is_file(),
            "has_template": (child / "template.json").is_file(),
            "has_candidates": (child / "candidates.json").is_file() or (child / "candidates_coarse.json").is_file(),
        })
    return items


def create_project(projects_root, project_id, name, video_paths=None):
    target = project_dir(projects_root, project_id)
    if target.exists():
        raise ValueError(f"プロジェクト '{project_id}' は既に存在します")
    target.mkdir(parents=True, exist_ok=False)
    meta = {
        "project_id": project_id,
        "name": (name or project_id).strip(),
        "is_demo": False,
        "video_paths": [p.strip() for p in (video_paths or []) if p.strip()],
        "seat_zone_id": "workstation_main",
        "ingest_fps": 2.0,
        "refine_fps": 10,
        "refine_radius": 12.0,
    }
    write_json(target / "project.json", meta, indent=2)
    write_json(target / "reviews.json", {}, indent=2)
    return meta


def load_meta(pdir):
    meta_path = Path(pdir) / "project.json"
    if meta_path.is_file():
        meta = read_json(meta_path)
    else:
        meta = {"project_id": Path(pdir).name, "name": Path(pdir).name, "is_demo": False}
    meta.setdefault("video_paths", [])
    meta.setdefault("seat_zone_id", "bench")
    meta.setdefault("ingest_fps", 2.0)
    meta.setdefault("refine_fps", 10)
    meta.setdefault("refine_radius", 12.0)
    return meta


def save_meta(pdir, meta):
    write_json(Path(pdir) / "project.json", meta, indent=2)


def load_optional_json(path):
    path = Path(path)
    if not path.is_file():
        return None
    return read_json(path)


def candidates_file(pdir):
    pdir = Path(pdir)
    refined = pdir / "candidates.json"
    if refined.is_file():
        return refined
    coarse = pdir / "candidates_coarse.json"
    if coarse.is_file():
        return coarse
    return None


def load_candidates(pdir):
    path = candidates_file(pdir)
    if path is None:
        return None, None
    doc = read_json(path)
    schemas.candidates(doc)
    return path, doc


def load_reviews(pdir):
    path = Path(pdir) / "reviews.json"
    if not path.is_file():
        return {}
    return read_json(path)


def save_reviews(pdir, reviews):
    write_json(Path(pdir) / "reviews.json", reviews, indent=2)


def update_review_status(pdir, cycle_id, status, note=None):
    if status not in ("pending", "ok", "ng"):
        raise ValueError("ステータスは pending / ok / ng のいずれかを指定してください")
    _, doc = load_candidates(pdir)
    if doc is None or not any(c["cycle_id"] == cycle_id for c in doc["candidates"]):
        raise ValueError(f"候補 {cycle_id} が見つかりません")
    reviews = load_reviews(pdir)
    entry = dict(reviews.get(cycle_id, {}))
    entry["status"] = status
    if note is not None:
        entry["note"] = note.strip()
    reviews[cycle_id] = entry
    save_reviews(pdir, reviews)
    return entry


def adjust_candidate_boundary(pdir, cycle_id, start_sec, end_sec):
    path, doc = load_candidates(pdir)
    if doc is None:
        raise ValueError("候補ファイルが存在しません")
    start_sec = round(float(start_sec), 3)
    end_sec = round(float(end_sec), 3)
    if not (schemas.number(start_sec) and schemas.number(end_sec) and 0 <= start_sec < end_sec):
        raise ValueError("開始時刻は0以上かつ終了時刻より前である必要があります")
    timeline = load_optional_json(Path(pdir) / "timeline.json")
    if timeline is not None and end_sec > timeline["duration_sec"] + 0.01:
        end_sec = round(float(timeline["duration_sec"]), 3)
        if start_sec >= end_sec:
            raise ValueError("開始時刻が動画尺を超えています")
    target = next((c for c in doc["candidates"] if c["cycle_id"] == cycle_id), None)
    if target is None:
        raise ValueError(f"候補 {cycle_id} が見つかりません")
    target.update(interval_fields(start_sec, end_sec))
    doc["candidates"].sort(key=lambda item: item["start_sec"])
    schemas.candidates(doc)
    write_json(path, doc, indent=2)
    write_candidates_csv(doc, Path(pdir) / "candidates.csv")
    return target


def add_candidate_to_bank(pdir, cycle_id, template_id, label):
    pdir = Path(pdir)
    cand_path, doc = load_candidates(pdir)
    if cand_path is None or doc is None:
        raise ValueError("候補ファイルが存在しません")
    row = next((c for c in doc["candidates"] if c["cycle_id"] == cycle_id), None)
    if row is None:
        raise ValueError(f"候補 {cycle_id} が見つかりません")
    bank_path = pdir / "template_bank.json"
    timeline_path = pdir / "timeline.json"
    zones_path = pdir / "zones.json"
    bank_add(
        cand_path,
        cycle_id,
        bank_path,
        template_id.strip(),
        label,
        start=row["start_sec"],
        end=row["end_sec"],
        timeline=timeline_path if timeline_path.is_file() else None,
        zones=zones_path if zones_path.is_file() else None,
    )
    reviews = load_reviews(pdir)
    entry = dict(reviews.get(cycle_id, {}))
    entry["status"] = "ok" if label == "positive" else "ng"
    entry["bank_added"] = True
    entry["bank_template_id"] = template_id.strip()
    entry["bank_label"] = label
    reviews[cycle_id] = entry
    save_reviews(pdir, reviews)
    return entry


def artifact_summary(pdir):
    pdir = Path(pdir)
    specs = [
        ("ingest", "1. 動画索引化 (tas-ingest)", "timeline.json"),
        ("extract", "2. 骨格抽出 (tas-extract)", "tracks_pose.parquet"),
        ("state", "3. 席状態列化 (tas-state)", "seat_states.parquet"),
        ("match", "4. 見本照合 (tas-match)", "candidates_coarse.json"),
        ("refine", "5. 境界精緻化 (tas-refine)", "candidates.json"),
    ]
    rows = []
    for key, label, filename in specs:
        fpath = pdir / filename
        exists = fpath.is_file()
        size_kb = round(fpath.stat().st_size / 1024, 1) if exists else None
        rows.append({
            "step": key,
            "label": label,
            "filename": filename,
            "exists": exists,
            "size_kb": size_kb,
        })
    return rows
