"""Regression tests for setup.ps1, scripts/fetch_models.py and the uv settings."""

from __future__ import annotations

import importlib.util
import io
import re
import shutil
import ssl
import subprocess
import sys
import tomllib
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SETUP = ROOT / "setup.ps1"

_spec = importlib.util.spec_from_file_location("fetch_models", ROOT / "scripts" / "fetch_models.py")
fetch_models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_models)

needs_powershell = pytest.mark.skipif(
    sys.platform != "win32" or shutil.which("powershell") is None,
    reason="Windows PowerShell is required",
)


def run_powershell(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), *args],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=60,
    )


@needs_powershell
def test_setup_script_has_bom_and_parses(tmp_path: Path) -> None:
    assert SETUP.read_bytes().startswith(b"\xef\xbb\xbf")
    checker = tmp_path / "parse.ps1"
    checker.write_text(
        "param([string]$Path)\n$errs = $null\n"
        "[void][Management.Automation.Language.Parser]::ParseFile($Path, [ref]$null, [ref]$errs)\n"
        "$errs | ForEach-Object { $_.Message }\nexit @($errs).Count\n",
        encoding="utf-8-sig",
    )
    result = run_powershell(checker, str(SETUP))
    assert result.returncode == 0, result.stdout


@needs_powershell
def test_ffmpeg_check_accepts_working_command_with_long_output(tmp_path: Path) -> None:
    # The fake tool keeps writing after line 1, so stopping the pipeline early kills it.
    fake = tmp_path / "fake_ffmpeg.py"
    fake.write_text(
        "import time\nprint('ffmpeg version test', flush=True)\n"
        "for i in range(20):\n    time.sleep(0.01)\n    print('line', i, flush=True)\n",
        encoding="utf-8",
    )
    text = SETUP.read_text(encoding="utf-8-sig")
    # From the line that runs FFmpeg to the line that reports it.
    match = re.search(
        r"^\$ffmpeg\w+ = [^\n]*& \$ffmpegPath.*?^Write-Host \"\[OK\] ffmpeg [^\n]*$", text, re.M | re.S
    )
    assert match is not None
    block = match.group(0).replace("& $ffmpegPath", "& $Python $Fake")
    script = tmp_path / "check.ps1"
    script.write_text(
        "param([string]$Python, [string]$Fake)\nSet-StrictMode -Version Latest\n"
        "$ErrorActionPreference = 'Stop'\n" + block + "\n",
        encoding="utf-8-sig",
    )
    result = run_powershell(script, sys.executable, str(fake))
    assert result.returncode == 0, result.stderr
    assert "ffmpeg version test" in result.stdout


class _Response(io.BytesIO):
    headers: dict[str, str] = {}


def _cert_error() -> urllib.error.URLError:
    return urllib.error.URLError(ssl.SSLCertVerificationError("CERTIFICATE_VERIFY_FAILED"))


def test_download_falls_back_to_certifi_with_verification_enabled(tmp_path, monkeypatch) -> None:
    contexts = []

    def fake_urlopen(req, timeout, context=None):
        contexts.append(context)
        if context is None:
            raise _cert_error()
        return _Response(b"model")

    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", fake_urlopen)
    dest = tmp_path / "m.onnx"
    fetch_models.download_file("https://example.invalid/m.onnx", dest, retries=1)

    assert dest.read_bytes() == b"model"
    assert len(contexts) == 2
    assert contexts[1].verify_mode == ssl.CERT_REQUIRED
    assert contexts[1].check_hostname


def test_download_fails_when_certifi_also_rejects(tmp_path, monkeypatch) -> None:
    def fake_urlopen(req, timeout, context=None):
        raise _cert_error()

    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", fake_urlopen)
    dest = tmp_path / "m.onnx"
    with pytest.raises(RuntimeError, match="CERTIFICATE_VERIFY_FAILED"):
        fetch_models.download_file("https://example.invalid/m.onnx", dest, retries=1)
    assert not dest.exists()


def test_other_errors_do_not_use_certifi(tmp_path, monkeypatch) -> None:
    contexts = []

    def fake_urlopen(req, timeout, context=None):
        contexts.append(context)
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(fetch_models.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="timed out"):
        fetch_models.download_file("https://example.invalid/m.onnx", tmp_path / "m.onnx", retries=1)
    assert contexts == [None]


def test_uv_downloads_python_from_github() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    mirror = config["tool"]["uv"]["python-install-mirror"]
    assert mirror == "https://github.com/astral-sh/python-build-standalone/releases/download"
