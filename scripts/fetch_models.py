"""Fetch and verify ONNX model weights defined in models/manifest.json.

Uses only the Python standard library, plus certifi when it is installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

CHUNK_SIZE = 1024 * 1024  # 1 MiB


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parent.parent


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def verify_file(path: Path, expected_sha256: str, expected_size: int | None = None) -> tuple[bool, str]:
    if not path.is_file():
        return False, "file does not exist"
    actual_size = path.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        return False, f"size mismatch (actual={actual_size}, expected={expected_size})"
    actual_sha = compute_sha256(path)
    if actual_sha != expected_sha256.lower():
        return False, f"sha256 mismatch (actual={actual_sha}, expected={expected_sha256.lower()})"
    return True, f"ok ({actual_size:,} bytes, sha256={actual_sha[:16]}...)"


def open_url(req: urllib.request.Request, timeout: int) -> Any:
    """Open a URL, checking certificates again with certifi if the default store fails.

    On Windows the store can hold both a root CA and a cross-signed copy of it. Which one
    OpenSSL uses varies per process, so a valid site may fail verification at random.
    Verification stays enabled in both attempts.
    """
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.URLError as exc:
        if not isinstance(exc.reason, ssl.SSLCertVerificationError):
            raise
        try:
            import certifi
        except ImportError:
            raise exc from None
        print("  [INFO] Certificate check failed with the system store; retrying with certifi.", flush=True)
        context = ssl.create_default_context(cafile=certifi.where())
        return urllib.request.urlopen(req, timeout=timeout, context=context)


def download_file(url: str, dest: Path, retries: int = 3, timeout: int = 60) -> None:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "tas-proto-fetch-models/1.0"},
            )
            with open_url(req, timeout) as resp:
                total_hdr = resp.headers.get("Content-Length")
                total_bytes = int(total_hdr) if total_hdr and total_hdr.isdigit() else None
                downloaded = 0
                last_print = 0.0
                with dest.open("wb") as out:
                    while True:
                        chunk = resp.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if now - last_print >= 1.0 or (total_bytes and downloaded >= total_bytes):
                            if total_bytes:
                                pct = downloaded * 100.0 / total_bytes
                                print(
                                    f"  downloading: {downloaded / (1024 * 1024):.1f} / "
                                    f"{total_bytes / (1024 * 1024):.1f} MiB ({pct:.1f}%)",
                                    flush=True,
                                )
                            else:
                                print(f"  downloading: {downloaded / (1024 * 1024):.1f} MiB", flush=True)
                            last_print = now
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            print(f"  [WARN] download attempt {attempt}/{retries} failed: {exc}", flush=True)
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def process_model(
    entry: dict[str, Any],
    models_dir: Path,
    temp_base: Path | None,
    verify_only: bool,
    force: bool,
) -> bool:
    model_id = entry["id"]
    filename = entry["filename"]
    target_path = models_dir / filename
    expected_sha = entry["sha256"]
    expected_size = entry.get("size_bytes")

    print(f"\n=== Model: {model_id} ({filename}) ===")
    if entry.get("local_verification_only"):
        print(f"  [NOTICE] {entry.get('license_notice', 'Local verification only.')}")

    if target_path.exists() and not force:
        ok, msg = verify_file(target_path, expected_sha, expected_size)
        if ok:
            print(f"  [SKIP] Already present and verified: {target_path} ({msg})")
            return True
        if verify_only:
            print(f"  [FAIL] Verification failed for {target_path}: {msg}")
            return False
        print(f"  [WARN] Existing file failed verification ({msg}); re-downloading...")
    elif verify_only:
        print(f"  [FAIL] Missing model file: {target_path}")
        return False

    models_dir.mkdir(parents=True, exist_ok=True)
    if temp_base is not None:
        temp_base.mkdir(parents=True, exist_ok=True)

    url = entry["source_url"]
    if not url:
        print('  [FAIL] Distribution URL is not defined; place the model locally and use --verify-only.')
        return False
    archive_type = entry.get("archive_type", "raw")
    print(f"  Source URL: {url}")

    with tempfile.TemporaryDirectory(prefix="tas_fetch_", dir=str(temp_base) if temp_base else None) as tmp_str:
        tmp_dir = Path(tmp_str)
        if archive_type == "raw":
            dl_path = tmp_dir / filename
            download_file(url, dl_path)
            ok, msg = verify_file(dl_path, expected_sha, expected_size)
            if not ok:
                print(f"  [FAIL] Downloaded file verification failed: {msg}")
                return False
            shutil.move(str(dl_path), str(target_path))
            print(f"  [OK] Saved and verified: {target_path} ({msg})")
            return True

        if archive_type == "zip":
            zip_name = entry.get("source_filename", f"{model_id}.zip")
            zip_path = tmp_dir / zip_name
            download_file(url, zip_path)

            arch_sha = entry.get("archive_sha256")
            arch_size = entry.get("archive_size_bytes")
            if arch_sha:
                ok_arch, msg_arch = verify_file(zip_path, arch_sha, arch_size)
                if not ok_arch:
                    print(f"  [FAIL] Archive verification failed: {msg_arch}")
                    return False
                print(f"  [OK] Archive verified: {msg_arch}")

            member = entry.get("archive_member")
            if not member:
                print("  [FAIL] Manifest zip entry missing 'archive_member'.")
                return False

            extracted_path = tmp_dir / filename
            with zipfile.ZipFile(zip_path, "r") as zf:
                if member not in zf.namelist():
                    print(f"  [FAIL] Member not found in archive: {member}")
                    return False
                with zf.open(member, "r") as src, extracted_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=CHUNK_SIZE)

            ok, msg = verify_file(extracted_path, expected_sha, expected_size)
            if not ok:
                print(f"  [FAIL] Extracted ONNX verification failed: {msg}")
                return False
            shutil.move(str(extracted_path), str(target_path))
            print(f"  [OK] Extracted and verified: {target_path} ({msg})")
            return True

        print(f"  [FAIL] Unsupported archive_type: {archive_type}")
        return False


def parse_args(argv: list[str]) -> argparse.Namespace:
    root = repo_root_from_script()
    default_manifest = root / "models" / "manifest.json"
    env_models_dir = os.environ.get("TAS_MODELS_DIR")
    default_models_dir = Path(env_models_dir) if env_models_dir else (root / "models")

    parser = argparse.ArgumentParser(
        description="Fetch and SHA256-verify ONNX models listed in models/manifest.json."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=default_manifest,
        help="Path to manifest.json (default: <repo>/models/manifest.json)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=default_models_dir,
        help="Directory to store ONNX model files (default: $TAS_MODELS_DIR or <repo>/models)",
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=None,
        help="Temporary directory for downloads/extraction (default: system TEMP)",
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="model_ids",
        default=None,
        help="Fetch only specified model id (repeatable).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing files against manifest SHA256; do not download.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if existing file matches SHA256.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    if not args.manifest.is_file():
        print(f"[ERROR] Manifest not found: {args.manifest}", file=sys.stderr)
        return 1

    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    models: list[dict[str, Any]] = data.get("models", [])
    if args.model_ids:
        wanted = set(args.model_ids)
        models = [m for m in models if m["id"] in wanted]
        missing_ids = wanted - {m["id"] for m in models}
        if missing_ids:
            print(f"[ERROR] Unknown model id(s): {', '.join(sorted(missing_ids))}", file=sys.stderr)
            return 1
    else:
        models = [m for m in models if m.get('source_url')]

    if not models:
        print("[ERROR] No models selected from manifest.", file=sys.stderr)
        return 1

    print(f"Manifest   : {args.manifest}")
    print(f"Models dir : {args.models_dir}")
    all_ok = True
    for entry in models:
        try:
            ok = process_model(
                entry=entry,
                models_dir=args.models_dir,
                temp_base=args.temp_dir,
                verify_only=args.verify_only,
                force=args.force,
            )
        except Exception as exc:
            print(f"  [FAIL] Unexpected error for {entry.get('id')}: {exc}", file=sys.stderr)
            ok = False
        all_ok = all_ok and ok

    if all_ok:
        print("\n[SUCCESS] All model weights verified.")
        return 0
    print("\n[FAILED] One or more model weights failed fetch/verification.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
