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
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .config import Settings
from .media import MAX_INLINE_BYTES, digest, key_for


LOG = logging.getLogger(__name__)
NANOS = 10**9
# Flash has a separate input limit. Argon shares the same number of tokens
# between input and output (including reasoning) in a single request.
# https://docs.cloud.google.com/gemini/platform/models/gemini/3-8-flash
# https://docs.cloud.google.com/gemini/platform/models/gemini/4-argon
MODEL_INPUT_LIMIT = 1_048_576
OUTPUT_LIMITS = {"gemini-3.8-flash": 65_536, "gemini-4-argon": 32_768}
STANDARD_LOCATIONS = {"gemini-3.8-flash": {"global", "us", "eu"}, "gemini-4-argon": {"global"}}
# https://docs.cloud.google.com/gemini/platform/resources/locations#multi-region-endpoints
ENDPOINT_HOSTS = {"global": "aiplatform.googleapis.com", "us": "aiplatform.us.rep.googleapis.com",
                  "eu": "aiplatform.eu.rep.googleapis.com"}
CERTIFIED_GENERATION_FIELDS = {"candidateCount", "maxOutputTokens", "mediaResolution", "thinkingConfig",
                               "responseMimeType", "responseSchema"}


class BudgetStop(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def supported_response_schema(schema) -> bool:
    # Restrict structured output to the schema subset our requests use.
    if not isinstance(schema, dict):
        return False
    kind = schema.get("type")
    if kind == "OBJECT":
        properties = schema.get("properties")
        required = schema.get("required", [])
        return (schema.keys() <= {"type", "properties", "required"} and isinstance(properties, dict)
                and bool(properties) and isinstance(required, list)
                and all(isinstance(name, str) and name in properties for name in required)
                and all(isinstance(name, str) and name and supported_response_schema(child)
                        for name, child in properties.items()))
    if kind == "ARRAY":
        minimum, maximum = schema.get("minItems", 0), schema.get("maxItems")
        return (schema.keys() <= {"type", "items", "minItems", "maxItems"}
                and type(minimum) is int and minimum >= 0
                and ("maxItems" not in schema or type(maximum) is int and maximum >= minimum)
                and supported_response_schema(schema.get("items")))
    if kind == "STRING" and "enum" in schema:
        choices = schema["enum"]
        return (schema.keys() == {"type", "enum"} and isinstance(choices, list) and bool(choices)
                and all(isinstance(choice, str) for choice in choices))
    return kind in ("INTEGER", "NUMBER", "STRING") and schema.keys() == {"type"}


class VertexClient:
    def __init__(self, settings: Settings):
        if not settings.project:
            raise ValueError("Set TAS_PROJECT to your Vertex AI project ID")
        location = settings.location
        self.location = location
        host = ENDPOINT_HOSTS.get(location, f"{location}-aiplatform.googleapis.com")
        self.endpoint = (f"https://{host}/v1beta1/projects/{settings.project}/locations/"
                         f"{location}/publishers/google/models/")
        self.auth = settings.auth
        self._token = ""
        self._refresh_at = 0.0
        self._opener = build_opener(NoRedirect())

    def verified_token_bounds(self, model: str, body: dict, video: Path, frame_count: int) -> tuple[int, int] | None:
        # Only certify the single, foreground, static request built by generate.
        if self.location not in STANDARD_LOCATIONS.get(model, ()):
            return None
        if not isinstance(body, dict) or body.keys() != {"prompt", "video", "generation"}:
            return None
        prompt = body["prompt"]
        if not isinstance(prompt, str) or not prompt.strip() or type(frame_count) is not int or frame_count < 1:
            return None
        video_part = body.get("video")
        if not isinstance(video_part, dict) or video_part.keys() != {"videoMetadata"}:
            return None
        metadata = video_part["videoMetadata"]
        if not isinstance(metadata, dict) or metadata.keys() != {"fps"}:
            return None
        fps = metadata["fps"]
        if type(fps) not in (int, float) or not 0.01 <= fps <= 24:
            return None
        config = body.get("generation")
        if not isinstance(config, dict) or config.keys() - CERTIFIED_GENERATION_FIELDS:
            return None
        candidates, output = config.get("candidateCount"), config.get("maxOutputTokens")
        if (type(candidates) is not int or candidates != 1 or type(output) is not int
                or not 0 < output <= OUTPUT_LIMITS[model]):
            return None
        if "mediaResolution" in config and config["mediaResolution"] not in (
                "MEDIA_RESOLUTION_LOW", "MEDIA_RESOLUTION_MEDIUM", "MEDIA_RESOLUTION_HIGH"):
            return None
        if "thinkingConfig" in config:
            thinking = config["thinkingConfig"]
            if (not isinstance(thinking, dict) or thinking.keys() != {"thinkingLevel"}
                    or thinking["thinkingLevel"] not in ("LOW", "MEDIUM", "HIGH")):
                return None
        mime = config.get("responseMimeType", "text/plain")
        if mime not in ("text/plain", "application/json") or ("responseSchema" in config and (
                mime != "application/json" or not supported_response_schema(config["responseSchema"]))):
            return None
        return MODEL_INPUT_LIMIT, output

    def prepare(self) -> None:
        if time.monotonic() >= self._refresh_at:
            if self.auth == "adc-file" and not Path(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")).is_file():
                raise RuntimeError("For adc-file, set GOOGLE_APPLICATION_CREDENTIALS to an existing ADC file")
            command = "gcloud.cmd" if os.name == "nt" else "gcloud"
            try:
                auth = subprocess.run(
                    [command, "auth", "application-default", "print-access-token", "--quiet"],
                    capture_output=True, text=True, check=False, timeout=60,
                )
            except FileNotFoundError:
                raise RuntimeError(
                    "gcloud CLI not found. Install Google Cloud CLI and run gcloud auth application-default login."
                ) from None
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
                          headers={"Authorization": "Bearer " + self._token, "X-Vertex-AI-LLM-Request-Type": "shared",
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


def budget_limit_nanos(settings: Settings) -> Decimal:
    return min(Decimal(str(settings.budget_usd)),
               Decimal(str(settings.budget_jpy)) / Decimal(str(settings.jpy_per_usd))) * NANOS


def vertex_model_certified(model: str, location: str) -> bool:
    return location in STANDARD_LOCATIONS.get(model, ())


def vertex_reservation(model: str, input_limit: int, output_limit: int, rate: dict) -> int:
    if model == Settings.argon_model:
        # Cost is linear in the output count at full context. Check both ends
        # so an override with a higher input price also reserves enough.
        return max(token_charge(input_limit, 0, rate),
                   token_charge(input_limit - output_limit, output_limit, rate))
    return token_charge(input_limit, output_limit, rate)


def call_reservation_nanos(model: str, output_limit: int, rate: dict) -> int:
    return vertex_reservation(model, MODEL_INPUT_LIMIT, output_limit, rate)


def summarize_send_order(steps: list[tuple[str, str, int, int, int]], settings: Settings) -> dict:
    """Compute planning estimates and sequential Vertex reservation peaks in exact send order.

    Each step is (stage, model, max_output_tokens, estimated_nanos, reserve_nanos).
    """
    limit_nanos = budget_limit_nanos(settings)
    settled_nanos = 0
    peak_required_nanos = 0
    max_single_reserve_nanos = 0
    groups: list[dict] = []
    for stage, model, max_output_tokens, est_nanos, reserve_nanos in steps:
        step_required = settled_nanos + reserve_nanos
        peak_required_nanos = max(peak_required_nanos, step_required)
        max_single_reserve_nanos = max(max_single_reserve_nanos, reserve_nanos)
        settled_nanos += est_nanos
        if (groups and groups[-1]["stage"] == stage and groups[-1]["model"] == model
                and groups[-1]["max_output_tokens"] == max_output_tokens):
            group = groups[-1]
            group["calls"] += 1
            group["_est_nanos"] += est_nanos
            group["_peak_nanos"] = max(group["_peak_nanos"], step_required)
        else:
            groups.append({
                "stage": stage,
                "model": model,
                "calls": 1,
                "max_output_tokens": max_output_tokens,
                "single_reservation_usd": round(reserve_nanos / NANOS, 6),
                "single_reservation_jpy": round(reserve_nanos / NANOS * settings.jpy_per_usd, 2),
                "_est_nanos": est_nanos,
                "_peak_nanos": step_required,
            })
    peak_required_nanos = max(peak_required_nanos, settled_nanos)
    send_order = []
    for group in groups:
        est_nanos = group.pop("_est_nanos")
        peak_nanos = group.pop("_peak_nanos")
        group["estimated_stage_usd"] = round(est_nanos / NANOS, 6)
        group["peak_required_usd"] = round(peak_nanos / NANOS, 6)
        group["peak_required_jpy"] = round(peak_nanos / NANOS * settings.jpy_per_usd, 2)
        group["fits_budget"] = bool(peak_nanos < limit_nanos)
        send_order.append(group)
    budget_usd = min(settings.budget_usd, settings.budget_jpy / settings.jpy_per_usd)
    certified = all(vertex_model_certified(model, settings.location) for _, model, _, _, _ in steps)
    return {
        "estimated_usd": round(settled_nanos / NANOS, 6),
        "estimated_jpy": round(settled_nanos / NANOS * settings.jpy_per_usd, 2),
        "max_single_reservation_usd": round(max_single_reserve_nanos / NANOS, 6),
        "max_single_reservation_jpy": round(max_single_reserve_nanos / NANOS * settings.jpy_per_usd, 2),
        "required_budget_usd": round(peak_required_nanos / NANOS, 6),
        "required_budget_jpy": round(peak_required_nanos / NANOS * settings.jpy_per_usd, 2),
        "budget_usd": budget_usd,
        "budget_jpy": round(budget_usd * settings.jpy_per_usd, 2),
        "jpy_per_usd": settings.jpy_per_usd,
        "fits_budget": bool(peak_required_nanos < limit_nanos),
        "certified_for_vertex": certified,
        "send_order": send_order,
    }


def load_rates(file: Path, location: str) -> dict:
    prices = tomllib.loads(file.read_text(encoding="utf-8"), parse_float=Decimal)
    return prices["global" if location == "global" else "regional"]


def read_prices(settings: Settings, *, standard_floor: bool = False) -> dict:
    standard_file = Path(__file__).with_name("pricing.toml")
    file = Path(settings.pricing_file) if settings.pricing_file else standard_file
    rates = load_rates(file, settings.location)
    minimum = load_rates(standard_file, settings.location) if standard_floor and settings.pricing_file else {}
    models = {settings.flash_model}
    if settings.mode == "segment" or settings.tier == "full" or (
            settings.tier == "standard" and settings.argon_fraction):
        models.add(settings.argon_model)
    for model in models:
        for field in ("input", "output"):
            value = Decimal(rates.get(model, {}).get(field, 0))
            if not value.is_finite() or value <= 0:
                raise ValueError(f"Missing positive {field} price for {model}")
            rates[model][field] = max(value, minimum.get(model, {}).get(field, 0))
    # An external table may include additional models, but only the selected
    # models have had their rates validated and the standard floor applied.
    return {model: rates[model] for model in models}


def estimate_input_tokens(frame_count: int, body: dict) -> int:
    # Planning estimate only. Neither the frame allowance nor the text
    # allowance establishes a provider-guaranteed token ceiling.
    return frame_count * 1120 + len(json.dumps(body, ensure_ascii=False).encode("utf-8")) + 8192


def confirmed_usage(response: dict) -> tuple[int, int] | None:
    usage = response.get("usageMetadata") if isinstance(response, dict) else None
    if not isinstance(usage, dict):
        return None
    prompt, candidates, thoughts, total = (usage.get(field) for field in (
        "promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount", "totalTokenCount"))
    for field in ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount", "totalTokenCount"):
        if field in usage and (type(usage[field]) is not int or usage[field] < 0):
            return None
    if not prompt:
        return None
    reported_output = (candidates or 0) + (thoughts or 0)
    if total is None and (candidates is None or thoughts is None):
        return None
    output = total - prompt if total is not None else reported_output
    if output < reported_output:
        return None
    replies = response.get("candidates", [])
    if not isinstance(replies, list):
        return None
    for candidate in replies:
        content = candidate.get("content", {}) if isinstance(candidate, dict) else None
        parts = content.get("parts", []) if isinstance(content, dict) else None
        if not isinstance(parts, list):
            return None
        for part in parts:
            if not isinstance(part, dict):
                return None
            if not part.get("text"):
                continue
            own, other = (thoughts, candidates) if part.get("thought") else (candidates, thoughts)
            if own == 0 or output <= (other or 0):
                return None
    return prompt, output


class BudgetedGemini:
    def __init__(self, path: Path, settings: Settings, client=None):
        self.path = path
        self.client = client if client is not None else VertexClient(settings)
        self.rates = read_prices(settings, standard_floor=isinstance(self.client, VertexClient))
        self.limit = budget_limit_nanos(settings)
        self._send_lock = Lock()
        self.scope = [settings.project, settings.location, settings.auth, "v1beta1"]
        with closing(sqlite3.connect(path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                request_id TEXT PRIMARY KEY, model TEXT NOT NULL, reserved_nanos INTEGER NOT NULL,
                actual_nanos INTEGER, prompt_tokens INTEGER, output_tokens INTEGER, response TEXT)""")
            if db.execute("PRAGMA user_version").fetchone()[0] < 2:
                # Earlier versions could settle incomplete or contradictory usage.
                for request_id, response in db.execute(
                        "SELECT request_id, response FROM calls WHERE actual_nanos IS NOT NULL").fetchall():
                    try:
                        usage = confirmed_usage(json.loads(response)) if response is not None else None
                    except ValueError:
                        usage = None
                    if usage is None:
                        db.execute("""UPDATE calls SET actual_nanos = NULL, prompt_tokens = NULL, output_tokens = NULL
                                      WHERE request_id = ?""", (request_id,))
                db.execute("PRAGMA user_version = 2")

    def call(self, model: str, body: dict, video: Path, frame_count: int) -> dict:
        with self._send_lock:
            return self._call(model, body, video, frame_count)

    def _call(self, model: str, body: dict, video: Path, frame_count: int) -> dict:
        if model not in self.rates:
            raise BudgetStop(f"Model {model} is not enabled for this run; call skipped.")
        request_id = key_for([self.scope, model, body, digest(video)])
        rate = self.rates[model]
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
                if db.execute("SELECT 1 FROM calls WHERE actual_nanos IS NULL LIMIT 1").fetchone():
                    raise BudgetStop("A request has unresolved billing. Its reservation is retained; call skipped.")
                # A transport must certify limits for this exact request.
                certify = getattr(self.client, "verified_token_bounds", None)
                bounds = certify(model, body, video, frame_count) if certify is not None else None
                if (not isinstance(bounds, tuple) or len(bounds) != 2
                        or any(type(value) is not int or value <= 0 for value in bounds)):
                    raise BudgetStop("No verified input and output token bounds for this request; call skipped.")
                input_limit, output_limit = bounds
                reserve = (vertex_reservation(model, input_limit, output_limit, rate)
                           if isinstance(self.client, VertexClient) else token_charge(input_limit, output_limit, rate))
                total = db.execute("SELECT COALESCE(SUM(COALESCE(actual_nanos, reserved_nanos)), 0) FROM calls").fetchone()[0]
                if total + reserve >= self.limit:
                    raise BudgetStop(f"USD {(total + reserve) / NANOS:.6f} would reach the shared budget; call skipped")
                self.client.prepare()
                db.execute("INSERT INTO calls (request_id, model, reserved_nanos) VALUES (?, ?, ?)",
                           (request_id, model, reserve))
            LOG.info("%s %s reserved $%.6f (input limit %d, output limit %d)",
                     model, request_id[:12], reserve / NANOS, input_limit, output_limit)

            response = self.client.generate(model, body, video)
            usage = confirmed_usage(response)
            prompt, output = usage if usage is not None else (None, None)
            actual = token_charge(*usage, rate) if usage is not None else None
            with db:
                db.execute("""UPDATE calls SET actual_nanos = ?, prompt_tokens = ?, output_tokens = ?, response = ?
                            WHERE request_id = ?""", (actual, prompt, output, json.dumps(response), request_id))
            if actual is None:
                raise BudgetStop("Provider usage is incomplete or invalid. The request reservation is retained.")
            LOG.info("%s %s used %d input and %d output tokens, estimated $%.6f",
                     model, request_id[:12], prompt, output, actual / NANOS)
            if actual > reserve:
                raise BudgetStop("Provider usage exceeded the reservation. Future calls are stopped.")
            return response
