from __future__ import annotations

import base64
import json
import logging
import os
import sqlite3
import subprocess
import time
import tomllib
from contextlib import closing
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .config import Settings
from .media import MAX_INLINE_BYTES, digest, key_for


LOG = logging.getLogger(__name__)
NANOS = 10**9


class BudgetStop(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class VertexClient:
    def __init__(self, settings: Settings):
        if not settings.project:
            raise ValueError("Set TAS_PROJECT to your Vertex AI project ID")
        location = settings.location
        host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
        self.endpoint = (f"https://{host}/v1beta1/projects/{settings.project}/locations/"
                         f"{location}/publishers/google/models/")
        self.auth = settings.auth
        self._token = ""
        self._refresh_at = 0.0
        self._opener = build_opener(NoRedirect())

    def prepare(self) -> None:
        if time.monotonic() >= self._refresh_at:
            if self.auth == "adc-file" and not Path(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")).is_file():
                raise RuntimeError("For adc-file, set GOOGLE_APPLICATION_CREDENTIALS to an existing ADC file")
            command = "gcloud.cmd" if os.name == "nt" else "gcloud"
            auth = subprocess.run(
                [command, "auth", "application-default", "print-access-token", "--quiet"],
                capture_output=True, text=True, check=False, timeout=60,
            )
            if auth.returncode or not auth.stdout.strip():
                raise RuntimeError("ADC token unavailable. Run gcloud auth application-default login.")
            self._token = auth.stdout.strip()
            self._refresh_at = time.monotonic() + 45 * 60

    def generate(self, model: str, body: dict, video: Path) -> dict:
        if video.stat().st_size > MAX_INLINE_BYTES:
            raise ValueError("Observation exceeds the 15 MiB inline limit used by this client")
        video_part = {
            "inlineData": {"mimeType": "video/mp4", "data": base64.b64encode(video.read_bytes()).decode()},
            **body["video"],
        }
        payload = {"contents": [{"role": "user", "parts": [{"text": body["prompt"]}, video_part]}],
                   "generationConfig": body["generation"]}
        request = Request(self.endpoint + model + ":generateContent", data=json.dumps(payload).encode(),
                          headers={"Authorization": "Bearer " + self._token,
                                   "Content-Type": "application/json"}, method="POST")
        try:
            with self._opener.open(request, timeout=300) as response:
                return json.load(response)
        except HTTPError as error:
            try:
                details = json.load(error)["error"]
                status = details.get("status", "")
                reasons = [entry["reason"] for entry in details.get("details", []) if "reason" in entry]
            except (ValueError, KeyError, TypeError):
                status, reasons = "", []
            message = " ".join([f"Vertex HTTP {error.code}", status, *reasons]).strip()
            raise RuntimeError(message) from None
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Vertex connection failed ({type(error).__name__})") from None


def token_charge(input_tokens: int, output_tokens: int, rate: dict) -> int:
    dollars = input_tokens * rate["input"] + output_tokens * rate["output"]
    return int((dollars * (NANOS // 10**6)).to_integral_value(rounding=ROUND_CEILING))


def read_prices(settings: Settings) -> dict:
    file = Path(settings.pricing_file) if settings.pricing_file else Path(__file__).with_name("pricing.toml")
    prices = tomllib.loads(file.read_text(encoding="utf-8"), parse_float=Decimal)
    rates = prices["global" if settings.location == "global" else "regional"]
    models = {settings.flash_model}
    if settings.mode == "segment" or settings.tier == "full" or (
            settings.tier == "standard" and settings.argon_fraction):
        models.add(settings.argon_model)
    for model in models:
        for field in ("input", "output"):
            value = Decimal(rates.get(model, {}).get(field, 0))
            if not value.is_finite() or value <= 0:
                raise ValueError(f"Missing positive {field} price for {model}")
            rates[model][field] = value
    return rates


def estimate_input_tokens(frame_count: int, body: dict) -> int:
    # Video HIGH is approximately 280 tokens per frame. Reserve at least four
    # times that count even for LOW, plus text, schema, and protocol headroom.
    return frame_count * 1120 + len(json.dumps(body, ensure_ascii=False).encode("utf-8")) + 8192


class BudgetedGemini:
    def __init__(self, path: Path, settings: Settings, client=None):
        self.path = path
        self.rates = read_prices(settings)
        self.limit = min(Decimal(str(settings.budget_usd)),
                         Decimal(str(settings.budget_jpy)) / Decimal(str(settings.jpy_per_usd))) * NANOS
        self.client = client or VertexClient(settings)
        self.scope = [settings.project, settings.location, settings.auth, "v1beta1"]
        with closing(sqlite3.connect(path, timeout=30)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                request_id TEXT PRIMARY KEY, model TEXT NOT NULL, reserved_nanos INTEGER NOT NULL,
                actual_nanos INTEGER, prompt_tokens INTEGER, output_tokens INTEGER, response TEXT)""")

    def call(self, model: str, body: dict, video: Path, frame_count: int) -> dict:
        request_id = key_for([self.scope, model, body, digest(video)])
        rate = self.rates[model]
        input_limit = estimate_input_tokens(frame_count, body)
        output_limit = body["generation"]["maxOutputTokens"]
        reserve = token_charge(input_limit, output_limit, rate)
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT response, actual_nanos FROM calls WHERE request_id = ?",
                                 (request_id,)).fetchone()
                if row is not None:
                    if row[0] is None or row[1] is None:
                        raise BudgetStop("Previous request has unresolved billing. Its reservation is retained.")
                    return json.loads(row[0])
                overshoot = db.execute("SELECT 1 FROM calls WHERE actual_nanos > reserved_nanos LIMIT 1").fetchone()
                if overshoot:
                    raise BudgetStop("A prior response exceeded its reservation. Review the usage ledger.")
                total = db.execute("SELECT COALESCE(SUM(COALESCE(actual_nanos, reserved_nanos)), 0) FROM calls").fetchone()[0]
                if total + reserve >= self.limit:
                    raise BudgetStop(f"USD {(total + reserve) / NANOS:.6f} would reach the shared budget; call skipped")
                self.client.prepare()
                db.execute("INSERT INTO calls (request_id, model, reserved_nanos) VALUES (?, ?, ?)",
                           (request_id, model, reserve))
            LOG.info("%s %s reserved $%.6f for up to %d input and %d output tokens",
                     model, request_id[:12], reserve / NANOS, input_limit, output_limit)

            response = self.client.generate(model, body, video)
            usage = response.get("usageMetadata", {})
            prompt = usage.get("promptTokenCount")
            output = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
            if isinstance(prompt, int):
                output = max(output, usage.get("totalTokenCount", 0) - prompt)
            # A successful response without usage is preserved, with its reservation held.
            actual = token_charge(prompt, output, rate) if isinstance(prompt, int) and prompt > 0 else None
            with db:
                db.execute("""UPDATE calls SET actual_nanos = ?, prompt_tokens = ?, output_tokens = ?, response = ?
                            WHERE request_id = ?""", (actual, prompt, output, json.dumps(response), request_id))
            if actual is None:
                raise BudgetStop("Provider usage is missing. The request reservation is retained.")
            LOG.info("%s %s used %d input and %d output tokens, estimated $%.6f",
                     model, request_id[:12], prompt, output, actual / NANOS)
            if actual > reserve:
                raise BudgetStop("Provider usage exceeded the reservation. Future calls are stopped.")
            return response
