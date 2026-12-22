"""End-to-end GPU smoke test for tas-proto portable environment.

Checks:
1. NVIDIA GPU / driver status via nvidia-smi
2. Package hygiene (onnxruntime-gpu present; CPU onnxruntime, GUI opencv, forbidden packages absent)
3. ONNX Runtime CUDAExecutionProvider availability and active GPU execution (no silent CPU fallback)
4. Model weights existence and SHA256 verification against models/manifest.json
5. 10-second synthetic video (no humans) E2E YOLOX-m COCO + RTMPose-m Body7 GPU pipeline
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    hint: str = ""


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parent.parent


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def check_nvidia_gpu() -> tuple[CheckResult, dict[str, Any]]:
    info: dict[str, Any] = {}
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return (
            CheckResult(
                name="NVIDIA GPU / Driver",
                passed=False,
                detail="nvidia-smi not found in PATH",
                hint="Install the latest NVIDIA Windows GPU driver supporting CUDA 13.0+.",
            ),
            info,
        )

    try:
        q = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        summary = subprocess.run(
            [nvidia_smi],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return (
            CheckResult(
                name="NVIDIA GPU / Driver",
                passed=False,
                detail=f"nvidia-smi failed: {exc}",
                hint="Verify GPU is recognized in Device Manager and NVIDIA driver is healthy.",
            ),
            info,
        )

    lines = [line.strip() for line in q.stdout.splitlines() if line.strip()]
    cuda_match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9]+\.[0-9]+)", summary.stdout)
    cuda_ver = cuda_match.group(1) if cuda_match else "unknown"
    info["gpus"] = lines
    info["cuda_umd_version"] = cuda_ver

    if not lines:
        return (
            CheckResult(
                name="NVIDIA GPU / Driver",
                passed=False,
                detail="nvidia-smi returned no GPU entries",
                hint="Ensure an NVIDIA GPU is attached and enabled.",
            ),
            info,
        )

    cuda_ok = True
    hint = ""
    if cuda_ver != "unknown":
        try:
            major = int(cuda_ver.split(".")[0])
            if major < 13:
                cuda_ok = False
                hint = (
                    f"Detected CUDA UMD {cuda_ver}, but onnxruntime-gpu 1.30.0 requires CUDA 13.0+. "
                    "Update NVIDIA GPU driver."
                )
        except ValueError:
            pass

    detail = f"{'; '.join(lines)} | CUDA UMD: {cuda_ver}"
    return (
        CheckResult(name="NVIDIA GPU / Driver", passed=cuda_ok, detail=detail, hint=hint),
        info,
    )


def dist_version(pkg_name: str) -> str | None:
    try:
        return importlib_metadata.version(pkg_name)
    except importlib_metadata.PackageNotFoundError:
        return None


def check_package_hygiene() -> tuple[CheckResult, dict[str, Any]]:
    required_pkgs = ["onnxruntime-gpu", "rtmlib", "opencv-python-headless", "supervision"]
    forbidden_pkgs = [
        "onnxruntime",
        "opencv-python",
        "opencv-contrib-python",
        "torch",
        "ultralytics",
        "boxmot",
    ]
    found_required = {p: dist_version(p) for p in required_pkgs}
    found_forbidden = {p: dist_version(p) for p in forbidden_pkgs if dist_version(p) is not None}

    missing = [p for p, v in found_required.items() if v is None]
    info = {
        "required": found_required,
        "forbidden_present": found_forbidden,
    }

    if missing or found_forbidden:
        problems = []
        if missing:
            problems.append(f"missing={missing}")
        if found_forbidden:
            problems.append(f"forbidden_present={found_forbidden}")
        return (
            CheckResult(
                name="Package Hygiene",
                passed=False,
                detail="; ".join(problems),
                hint="Rebuild venv using `uv sync --frozen` with pyproject.toml exclude-dependencies.",
            ),
            info,
        )

    summary = ", ".join(f"{k}=={v}" for k, v in found_required.items())
    return (
        CheckResult(
            name="Package Hygiene",
            passed=True,
            detail=f"{summary} | CPU onnxruntime & forbidden packages absent",
        ),
        info,
    )


def check_models(manifest_path: Path, models_dir: Path) -> tuple[CheckResult, dict[str, Path]]:
    paths: dict[str, Path] = {}
    if not manifest_path.is_file():
        return (
            CheckResult(
                name="Model Weights (Manifest SHA256)",
                passed=False,
                detail=f"manifest not found: {manifest_path}",
                hint="Verify models/manifest.json exists in the repository.",
            ),
            paths,
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    verified_names: list[str] = []
    for entry in manifest.get("models", []):
        role = entry["role"]
        filename = entry["filename"]
        path = models_dir / filename
        paths[role] = path
        if not path.is_file():
            errors.append(f"missing {filename} in {models_dir}")
            continue
        actual_size = path.stat().st_size
        if entry.get("size_bytes") is not None and actual_size != entry["size_bytes"]:
            errors.append(f"{filename} size mismatch ({actual_size} != {entry['size_bytes']})")
            continue
        actual_sha = compute_sha256(path)
        if actual_sha != entry["sha256"].lower():
            errors.append(f"{filename} sha256 mismatch")
            continue
        verified_names.append(filename)

    if errors:
        return (
            CheckResult(
                name="Model Weights (Manifest SHA256)",
                passed=False,
                detail="; ".join(errors),
                hint=f"Run `python scripts/fetch_models.py --models-dir \"{models_dir}\"` to fetch models.",
            ),
            paths,
        )

    return (
        CheckResult(
            name="Model Weights (Manifest SHA256)",
            passed=True,
            detail=f"verified: {', '.join(verified_names)}",
        ),
        paths,
    )


def check_ffmpeg() -> CheckResult:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        return CheckResult(
            name="FFmpeg / FFprobe",
            passed=False,
            detail=f"ffmpeg={ffmpeg}, ffprobe={ffprobe}",
            hint="Install FFmpeg and add its bin directory to PATH.",
        )
    try:
        res = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, check=True, timeout=10)
        first_line = res.stdout.splitlines()[0] if res.stdout else "ok"
    except (subprocess.SubprocessError, OSError) as exc:
        return CheckResult(
            name="FFmpeg / FFprobe",
            passed=False,
            detail=f"ffmpeg execution failed: {exc}",
            hint="Check FFmpeg installation.",
        )
    return CheckResult(name="FFmpeg / FFprobe", passed=True, detail=first_line)


def run_e2e_gpu_pipeline(
    det_path: Path,
    pose_path: Path,
    duration_sec: int,
    temp_base: Path | None,
) -> tuple[CheckResult, CheckResult, dict[str, Any]]:
    metrics: dict[str, Any] = {}
    try:
        import cv2
        import onnxruntime as ort
    except Exception as exc:
        fail = CheckResult(
            name="ONNX Runtime CUDA EP",
            passed=False,
            detail=f"Failed to import cv2/onnxruntime: {exc}",
            hint="Ensure smoke_test.py is run with the project venv Python.",
        )
        return fail, CheckResult("E2E Pipeline (10s Dummy Video)", False, "skipped due to import error"), metrics

    # CRITICAL: Preload CUDA/cuDNN DLLs bundled inside venv nvidia packages before creating sessions.
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")
    else:
        return (
            CheckResult(
                name="ONNX Runtime CUDA EP",
                passed=False,
                detail="onnxruntime.preload_dlls is unavailable",
                hint="Ensure onnxruntime-gpu>=1.21 (expected 1.30.0) is installed.",
            ),
            CheckResult("E2E Pipeline (10s Dummy Video)", False, "skipped"),
            metrics,
        )

    avail_eps = ort.get_available_providers()
    metrics["ort_version"] = ort.__version__
    metrics["available_providers"] = avail_eps

    if "CUDAExecutionProvider" not in avail_eps:
        return (
            CheckResult(
                name="ONNX Runtime CUDA EP",
                passed=False,
                detail=f"CUDAExecutionProvider not available (available={avail_eps})",
                hint="Verify onnxruntime-gpu[cuda,cudnn]==1.30.0 is installed and CPU onnxruntime is absent.",
            ),
            CheckResult("E2E Pipeline (10s Dummy Video)", False, "skipped"),
            metrics,
        )

    from rtmlib import RTMPose, YOLOX

    t_init_start = time.perf_counter()
    det = YOLOX(
        str(det_path),
        model_input_size=(640, 640),
        det_mode="multiclass",
        backend="onnxruntime",
        device="cuda",
    )
    pose = RTMPose(
        str(pose_path),
        model_input_size=(192, 256),
        backend="onnxruntime",
        device="cuda",
    )
    init_sec = time.perf_counter() - t_init_start

    det_eps = det.session.get_providers()
    pose_eps = pose.session.get_providers()
    metrics["init_sec"] = round(init_sec, 3)
    metrics["det_active_providers"] = det_eps
    metrics["pose_active_providers"] = pose_eps

    det_cuda_active = len(det_eps) > 0 and det_eps[0] == "CUDAExecutionProvider"
    pose_cuda_active = len(pose_eps) > 0 and pose_eps[0] == "CUDAExecutionProvider"

    if not (det_cuda_active and pose_cuda_active):
        return (
            CheckResult(
                name="ONNX Runtime CUDA EP",
                passed=False,
                detail=(
                    f"Silent CPU fallback detected! det_eps={det_eps}, pose_eps={pose_eps}"
                ),
                hint=(
                    "Confirm NVIDIA driver supports CUDA 13.0+, nvidia-* CUDA/cuDNN wheels are "
                    "installed in the venv, and ort.preload_dlls(directory='') succeeded."
                ),
            ),
            CheckResult("E2E Pipeline (10s Dummy Video)", False, "aborted due to CPU fallback"),
            metrics,
        )

    ep_check = CheckResult(
        name="ONNX Runtime CUDA EP",
        passed=True,
        detail=(
            f"ort=={ort.__version__} | det={det_eps[0]} | pose={pose_eps[0]} "
            f"(no CPU fallback, init={init_sec:.3f}s)"
        ),
    )

    if temp_base is not None:
        temp_base.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="tas_smoke_", dir=str(temp_base) if temp_base else None) as tmp_str:
        dummy_video = Path(tmp_str) / f"dummy_{duration_sec}s.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=duration={duration_sec}:size=1920x1080:rate=30",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-loglevel",
            "error",
            str(dummy_video),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
        except (subprocess.SubprocessError, OSError) as exc:
            return (
                ep_check,
                CheckResult(
                    name="E2E Pipeline (10s Dummy Video)",
                    passed=False,
                    detail=f"Failed to generate dummy video via ffmpeg: {exc}",
                    hint="Verify ffmpeg supports libx264 and lavfi testsrc2.",
                ),
                metrics,
            )

        cap = cv2.VideoCapture(str(dummy_video))
        if not cap.isOpened():
            return (
                ep_check,
                CheckResult(
                    name="E2E Pipeline (10s Dummy Video)",
                    passed=False,
                    detail="OpenCV failed to open generated dummy video",
                    hint="Check opencv-python-headless installation.",
                ),
                metrics,
            )

        frames = 0
        detected_persons = 0
        pose_calls = 0
        last_kpts_shape: tuple[int, ...] | None = None
        last_scores_shape: tuple[int, ...] | None = None

        t_proc_start = time.perf_counter()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames += 1
                boxes, cls_inds = det(frame)
                person_boxes = [b for b, c in zip(boxes, cls_inds) if int(c) == 0]
                detected_persons += len(person_boxes)
                # When person_boxes is empty (dummy test pattern), RTMPose runs on full-frame ROI
                # so the pose GPU graph is verified end-to-end on every frame.
                kpts, scores = pose(frame, bboxes=person_boxes)
                pose_calls += 1
                last_kpts_shape = tuple(kpts.shape)
                last_scores_shape = tuple(scores.shape)
        finally:
            cap.release()
        proc_sec = time.perf_counter() - t_proc_start

    expected_frames = duration_sec * 30
    fps = frames / proc_sec if proc_sec > 0 else 0.0
    metrics.update(
        {
            "duration_sec": duration_sec,
            "frames": frames,
            "expected_frames": expected_frames,
            "detected_persons": detected_persons,
            "pose_calls": pose_calls,
            "last_kpts_shape": list(last_kpts_shape) if last_kpts_shape else None,
            "last_scores_shape": list(last_scores_shape) if last_scores_shape else None,
            "pipeline_sec": round(proc_sec, 3),
            "fps": round(fps, 2),
        }
    )

    shape_ok = (
        last_kpts_shape is not None
        and len(last_kpts_shape) == 3
        and last_kpts_shape[1:] == (17, 2)
        and last_scores_shape is not None
        and len(last_scores_shape) == 2
        and last_scores_shape[1] == 17
    )
    frames_ok = frames == expected_frames and pose_calls == frames

    if not (frames_ok and shape_ok):
        return (
            ep_check,
            CheckResult(
                name="E2E Pipeline (10s Dummy Video)",
                passed=False,
                detail=(
                    f"Unexpected output: frames={frames}/{expected_frames}, "
                    f"pose_calls={pose_calls}, kpts={last_kpts_shape}, scores={last_scores_shape}"
                ),
                hint="Inspect model input sizes and OpenCV video decoding.",
            ),
            metrics,
        )

    return (
        ep_check,
        CheckResult(
            name="E2E Pipeline (10s Dummy Video)",
            passed=True,
            detail=(
                f"{frames} frames in {proc_sec:.3f}s ({fps:.2f} FPS) | "
                f"persons={detected_persons}, pose_calls={pose_calls}, "
                f"kpts={last_kpts_shape}, scores={last_scores_shape}"
            ),
        ),
        metrics,
    )


def parse_args(argv: list[str]) -> argparse.Namespace:
    root = repo_root_from_script()
    env_models = os.environ.get("TAS_MODELS_DIR")
    default_models_dir = Path(env_models) if env_models else (root / "models")

    parser = argparse.ArgumentParser(description="Run GPU end-to-end smoke test for tas-proto.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=root / "models" / "manifest.json",
        help="Path to models/manifest.json",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=default_models_dir,
        help="Directory containing ONNX models (default: $TAS_MODELS_DIR or <repo>/models)",
    )
    parser.add_argument(
        "--duration-sec",
        type=int,
        default=10,
        help="Duration of synthetic dummy video in seconds (default: 10)",
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=None,
        help="Temporary directory for dummy video (cleaned up automatically)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save structured smoke test results as JSON",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    print("=== tas-proto GPU Smoke Test ===")
    print(f"Python     : {sys.executable} ({sys.version.split()[0]})")
    print(f"Models dir : {args.models_dir}")
    print(f"Manifest   : {args.manifest}")

    results: list[CheckResult] = []
    report: dict[str, Any] = {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
    }

    gpu_res, gpu_info = check_nvidia_gpu()
    results.append(gpu_res)
    report["gpu"] = gpu_info

    pkg_res, pkg_info = check_package_hygiene()
    results.append(pkg_res)
    report["packages"] = pkg_info

    ff_res = check_ffmpeg()
    results.append(ff_res)

    model_res, model_paths = check_models(args.manifest, args.models_dir)
    results.append(model_res)

    if model_res.passed and ff_res.passed and pkg_res.passed:
        det_path = model_paths.get("person_detector")
        pose_path = model_paths.get("pose_estimator")
        if det_path and pose_path:
            ep_res, e2e_res, e2e_metrics = run_e2e_gpu_pipeline(
                det_path=det_path,
                pose_path=pose_path,
                duration_sec=args.duration_sec,
                temp_base=args.temp_dir,
            )
            results.append(ep_res)
            results.append(e2e_res)
            report["e2e"] = e2e_metrics
        else:
            results.append(
                CheckResult(
                    name="E2E Pipeline (10s Dummy Video)",
                    passed=False,
                    detail="Manifest missing person_detector or pose_estimator role",
                )
            )
    else:
        results.append(
            CheckResult(
                name="ONNX Runtime CUDA EP",
                passed=False,
                detail="Skipped because prerequisite checks failed",
            )
        )
        results.append(
            CheckResult(
                name="E2E Pipeline (10s Dummy Video)",
                passed=False,
                detail="Skipped because prerequisite checks failed",
            )
        )

    print("\n--- Summary ---")
    all_passed = True
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"[{status}] {r.name}: {r.detail}")
        if not r.passed and r.hint:
            print(f"       -> Hint: {r.hint}")
        all_passed = all_passed and r.passed

    print(
        "\n[NOTE] The synthetic test video contains no people. "
        "Use footage showing people to evaluate pose estimation accuracy."
    )
    print(
        "[NOTE] RTMPose-m Body7 weights are for LOCAL VERIFICATION ONLY. "
        "For production or redistribution, choose a model whose terms permit that use."
    )

    report["checks"] = [asdict(r) for r in results]
    report["overall_pass"] = all_passed
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if all_passed:
        print("\nSMOKE TEST: PASS")
        return 0
    print("\nSMOKE TEST: FAIL", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
