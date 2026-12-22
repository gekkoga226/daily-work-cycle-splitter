"""Background subprocess runner that invokes existing tas-proto CLIs without modifying engines."""
from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import threading

from .project_store import load_meta, load_optional_json


@dataclass
class JobState:
    status: str = "idle"  # idle | running | done | error
    current_step: str = ""
    started_at: str = ""
    finished_at: str = ""
    exit_code: int | None = None
    logs: list[str] = field(default_factory=list)


class PipelineRunner:
    """Runs existing tas-proto CLI modules as thin subprocesses and streams logs for htmx polling."""

    def __init__(self, models_dir, cache_dir=None):
        self.models_dir = Path(models_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()

    def get_state(self, project_id):
        with self._lock:
            state = self._jobs.get(project_id)
            if state is None:
                return JobState()
            return JobState(
                status=state.status,
                current_step=state.current_step,
                started_at=state.started_at,
                finished_at=state.finished_at,
                exit_code=state.exit_code,
                logs=list(state.logs[-120:]),
            )

    def _build_commands(self, project_dir: Path, step: str):
        meta = load_meta(project_dir)
        py = sys.executable
        video_paths = meta.get("video_paths") or []
        ingest_fps = str(meta.get("ingest_fps", 2.0))
        seat_id = meta.get("seat_zone_id") or ""
        refine_fps = str(int(meta.get("refine_fps", 10)))
        refine_radius = str(meta.get("refine_radius", 12.0))

        timeline_path = project_dir / "timeline.json"
        tracks_path = project_dir / "tracks_pose.parquet"
        zones_path = project_dir / "zones.json"
        states_path = project_dir / "seat_states.parquet"
        template_path = project_dir / "template_bank.json"
        if not template_path.is_file():
            template_path = project_dir / "template.json"
        coarse_path = project_dir / "candidates_coarse.json"
        refined_path = project_dir / "candidates.json"

        def cli_cmd(module_name, cli_name, *cli_args):
            return [
                py,
                "-c",
                f"import sys; from tas_proto.{module_name} import main; sys.argv[0]={cli_name!r}; main()",
                *cli_args,
            ]

        def cmd_for(name):
            if name == "ingest":
                if not video_paths:
                    raise ValueError("動画パスが未登録です。先にローカルMP4パスを指定して保存してください。")
                missing = [p for p in video_paths if not Path(p).exists()]
                if missing:
                    raise ValueError(f"指定された動画パスが見つかりません: {missing[0]}")
                return (
                    "ingest",
                    cli_cmd("tas_ingest", "tas-ingest", *video_paths, "--fps", ingest_fps, "--output", str(timeline_path)),
                )
            if name == "extract":
                if not timeline_path.is_file():
                    raise ValueError("timeline.json が未作成です。先に「1. 動画索引化」を実行してください。")
                return (
                    "extract",
                    cli_cmd(
                        "tas_extract", "tas-extract",
                        str(timeline_path),
                        "--models-dir", str(self.models_dir),
                        "--output", str(tracks_path),
                    ),
                )
            if name == "state":
                if not tracks_path.is_file() or not zones_path.is_file():
                    raise ValueError("tracks_pose.parquet と zones.json が必要です。")
                args = [
                    str(tracks_path), str(zones_path),
                    "--timeline", str(timeline_path),
                    "--output", str(states_path),
                ]
                zones_doc = load_optional_json(zones_path)
                workstations = [z["zone_id"] for z in (zones_doc or {}).get("zones", []) if z.get("role") == "workstation"]
                if seat_id and (len(workstations) > 1 or seat_id in workstations):
                    args.extend(["--seat-zone-id", seat_id])
                return ("state", cli_cmd("tas_state", "tas-state", *args))
            if name == "match":
                if not states_path.is_file() or not template_path.is_file():
                    raise ValueError("seat_states.parquet と template.json（または template_bank.json）が必要です。")
                return (
                    "match",
                    cli_cmd(
                        "tas_match", "tas-match",
                        str(states_path), str(template_path),
                        "--run-id", project_dir.name,
                        "--output", str(coarse_path),
                    ),
                )
            if name == "refine":
                if not coarse_path.is_file():
                    raise ValueError("candidates_coarse.json が未作成です。先に「4. 見本照合」を実行してください。")
                if not timeline_path.is_file() or not zones_path.is_file():
                    raise ValueError("timeline.json と zones.json が必要です。")
                return (
                    "refine",
                    cli_cmd(
                        "tas_refine", "tas-refine",
                        str(coarse_path),
                        "--timeline", str(timeline_path),
                        "--zones", str(zones_path),
                        "--models-dir", str(self.models_dir),
                        "--fps", refine_fps,
                        "--radius", refine_radius,
                        "--output", str(refined_path),
                    ),
                )
            raise ValueError(f"不明な処理ステップです: {name}")

        if step == "all":
            order = ["ingest", "extract", "state", "match", "refine"]
            return [cmd_for(s) for s in order]
        return [cmd_for(step)]

    def start(self, project_id: str, project_dir: Path, step: str):
        with self._lock:
            existing = self._jobs.get(project_id)
            if existing and existing.status == "running":
                raise RuntimeError("このプロジェクトでは別の処理が実行中です。")
        commands = self._build_commands(project_dir, step)
        job = JobState(
            status="running",
            current_step=commands[0][0],
            started_at=datetime.now().strftime("%H:%M:%S"),
            logs=[f"[{datetime.now().strftime('%H:%M:%S')}] ステップ '{step}' を開始しました"],
        )
        with self._lock:
            self._jobs[project_id] = job

        def worker():
            env = dict(os.environ)
            if self.cache_dir is not None:
                env["TAS_CACHE_DIR"] = str(self.cache_dir)
            log_file = project_dir / "pipeline.log"
            try:
                for step_name, cmd in commands:
                    with self._lock:
                        job.current_step = step_name
                        job.logs.append(f"$ {' '.join(cmd)}")
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(project_dir),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=env,
                    )
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        clean = line.rstrip("\r\n")
                        with self._lock:
                            job.logs.append(clean)
                    rc = proc.wait()
                    if rc != 0:
                        with self._lock:
                            job.status = "error"
                            job.exit_code = rc
                            job.finished_at = datetime.now().strftime("%H:%M:%S")
                            job.logs.append(f"[ERROR] ステップ '{step_name}' が終了コード {rc} で失敗しました")
                        log_file.write_text("\n".join(job.logs), encoding="utf-8")
                        return
                    with self._lock:
                        job.logs.append(f"[OK] ステップ '{step_name}' 完了")
                with self._lock:
                    job.status = "done"
                    job.exit_code = 0
                    job.finished_at = datetime.now().strftime("%H:%M:%S")
                    job.logs.append(f"[{job.finished_at}] 全指定ステップが正常完了しました")
                log_file.write_text("\n".join(job.logs), encoding="utf-8")
            except Exception as exc:
                with self._lock:
                    job.status = "error"
                    job.exit_code = 1
                    job.finished_at = datetime.now().strftime("%H:%M:%S")
                    job.logs.append(f"[ERROR] {exc}")
                log_file.write_text("\n".join(job.logs), encoding="utf-8")

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        return job
