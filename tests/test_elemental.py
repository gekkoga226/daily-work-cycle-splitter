import json
import shutil
import sqlite3
import subprocess
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest

from tas_proto.elemental.__main__ import run, scans
from tas_proto.elemental.config import Settings
from tas_proto.elemental.evaluate import match_boundaries, score
from tas_proto.elemental.gemini import BudgetedGemini, BudgetStop, VertexClient, estimate_input_tokens
from tas_proto.elemental.media import Window, digest, key_for, render
from tas_proto.elemental.observe import Observation, Span, request_for
from tas_proto.elemental.timeline import Candidate, Check, argon_checks, extract_candidates, integrate, plan_checks


LABELS = {"unknown": "Not visible", "waiting": "A pause", "walking": "Walking", "rework": "Correcting work"}


def observation(spans, pass_index=0, zoom=False, hands=None):
    return Observation(Window(0, 10, 0, 10, 10 if zoom else 2, pass_index),
                       Settings.argon_model if pass_index else Settings.flash_model, zoom, spans, hands or {})


def test_fixed_integration_rejects_disagreement_and_keeps_short_rework():
    flash = observation([Span(0, 3, "waiting"), Span(3, 4, "rework"), Span(4, 9, "waiting")])
    argon = observation([Span(0, 3, "waiting"), Span(3, 4, "walking"), Span(4, 9, "waiting")], 1)
    zoom_flash = observation([Span(3, 4, "rework")], zoom=True)
    zoom_argon = observation([Span(3, 4, "walking")], 1, zoom=True)

    as_intervals = lambda rows: [(row["start_s"], row["end_s"], row["label"]) for row in rows]
    resolved = integrate([flash, argon, zoom_flash], 10, .7)
    assert as_intervals(resolved) == [(0, 3, "waiting"), (3, 4, "rework"), (4, 9, "waiting"), (9, 10, "unknown")]
    unresolved = integrate([flash, argon, zoom_flash, zoom_argon], 10, .7)
    assert unresolved[1]["label"] == "unknown" and unresolved[1]["needs_review"]
    no_flash_check = integrate([flash, argon, zoom_argon], 10, .7)
    assert no_flash_check[1]["label"] == "unknown" and no_flash_check[1]["needs_review"]


def test_grouping_requests_preserves_both_sides_of_short_action_and_samples_elsewhere():
    settings = Settings(audit_fraction=1.0)
    coarse = observation([Span(0, 3, "waiting"), Span(3, 4, "rework"), Span(4, 10, "waiting")])
    timeline = integrate([coarse], 30, settings.min_confidence)
    candidates = extract_candidates([coarse], timeline, settings)
    checks = plan_checks(candidates, 30, settings)
    assert [(candidate.before, candidate.after) for candidate in checks[0].candidates] == [
        ("waiting", "rework"), ("rework", "waiting")]
    assert [(check.start, check.end) for check in checks if check.audit] == [(20, 30)]


def test_shift_settings_change_sampling_and_keep_argon_in_full_tier():
    standard = Settings(fps=4, second_offset_s=.125)
    windows = list(scans(standard, 240))
    second = [window for _, window in windows if window.pass_index == 1]
    assert [(item.start, item.core_end, item.fps) for item in second] == [
        (.125, 60, 4), (48.125, 180, 4), (168.125, 240, 4)]
    assert len(list(scans(replace(standard, second_observation=False), 240))) == 2
    assert any(model == standard.argon_model and window.start == 0
               for model, window in scans(replace(standard, tier="full", second_observation=False), 240))


class MockVertex:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def prepare(self):
        pass

    def verified_token_bounds(self, model, body, video, frames):
        # Synthetic ceilings chosen to retain the original budget scenarios.
        return estimate_input_tokens(frames, body), body["generation"]["maxOutputTokens"]

    def generate(self, model, body, video):
        self.calls += 1
        if self.fail:
            raise RuntimeError("network interrupted")
        return {"usageMetadata": {"promptTokenCount": 1500, "candidatesTokenCount": 50, "thoughtsTokenCount": 100},
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps({
                    "main": [{"startFrame": 0, "endFrame": 8, "label": "waiting", "confidence": .95}],
                    "left": [], "right": [],
                })}]}}]}


def test_budget_stops_before_call_and_cache_preserves_actual_usage(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"frames")
    ledger = tmp_path / "requests.sqlite3"
    vertex = MockVertex()
    body = {"generation": {"maxOutputTokens": 200}, "prompt": "sample"}
    settings = Settings(budget_usd=.03)
    gemini = BudgetedGemini(ledger, settings, vertex)
    response = gemini.call(settings.flash_model, body, video, 3)
    assert BudgetedGemini(ledger, settings, vertex).call(settings.flash_model, body, video, 3) == response
    with pytest.raises(BudgetStop):
        gemini.call(settings.flash_model, {**body, "prompt": "different"}, video, 100)
    assert vertex.calls == 1
    with sqlite3.connect(ledger) as connection:
        assert connection.execute("SELECT prompt_tokens, output_tokens, actual_nanos FROM calls").fetchone() == (
            1500, 150, 3_375_000)


def test_uncertain_spend_stays_reserved_and_is_not_sent_twice(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"frames")
    ledger = tmp_path / "requests.sqlite3"
    vertex = MockVertex(fail=True)
    body = {"generation": {"maxOutputTokens": 200}}
    settings = Settings(budget_usd=.035)
    with pytest.raises(RuntimeError, match="network interrupted"):
        BudgetedGemini(ledger, settings, vertex).call(settings.flash_model, body, video, 5)
    gemini = BudgetedGemini(ledger, settings, vertex)
    with pytest.raises(BudgetStop, match="unresolved billing"):
        gemini.call(settings.flash_model, body, video, 5)
    with pytest.raises(BudgetStop, match="unresolved billing"):
        gemini.call(settings.flash_model, {**body, "prompt": "another request"}, video, 5)
    assert vertex.calls == 1


def test_evaluation_matches_one_to_one_and_accounts_for_overlapping_annotations():
    assert match_boundaries([1, 1.3], [1.25, 1.5], .25) == [.25, .2]
    assert match_boundaries([1, 1.3], [1.25], .25) == [-.05]
    truth = [{"start_s": 0, "end_s": 2, "label": "waiting"},
             {"start_s": 1.5, "end_s": 3, "label": "walking"}]
    prediction = [{"start_s": 0, "end_s": 1.75, "label": "waiting"},
                  {"start_s": 1.75, "end_s": 4, "label": "walking"}]
    metrics = score(truth, prediction, 4)
    assert metrics["truth_boundaries"] == 3
    assert metrics["by_tolerance_s"]["1"]["missed"] == 2
    assert metrics["median_abs_error_s"] == metrics["p95_abs_error_s"] == .25
    assert metrics["annotated_s"] == 3 and metrics["label_agreement"] == 1


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg unavailable")
def test_pipeline_writes_outputs_and_reuses_coarse_call(tmp_path):
    input_path = tmp_path / "input.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=d=4:s=320x180:r=20",
                    "-c:v", "libx264", str(input_path)], check=True)
    settings = Settings(tier="cheap", audit_fraction=0)
    vertex = MockVertex()
    cache = tmp_path / "cache"
    cache.mkdir()
    for output in (tmp_path / "first", tmp_path / "second"):
        run(input_path, LABELS, output, cache, settings, 4, BudgetedGemini(cache / "requests.sqlite3", settings, vertex))
        timeline = json.loads((output / "timeline.json").read_text())
        assert timeline["main"] == [{"start_s": 0, "end_s": 4, "label": "waiting", "needs_review": False}]
        assert timeline["micro_events"] == []
        assert (output / "timeline.csv").read_text().splitlines()[1] == "0.0,4,waiting,False"
    assert vertex.calls == 1


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg unavailable")
@pytest.mark.parametrize(("start", "bound_size"), [(0, False), (.35, False), (0, True)])
def test_render_excludes_source_frames_at_or_after_end(tmp_path, start, bound_size):
    source = tmp_path / "contrast.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=160x90:r=20:d=1.1",
        "-f", "lavfi", "-i", "color=white:s=160x90:r=20:d=1.9",
        "-filter_complex", "concat=n=2:v=1:a=0", "-c:v", "libx264", str(source),
    ], check=True)
    window = Window(start, 1.1, start, 1.1, 2)
    path, count = render(source, "synthetic", window, tmp_path / "cache", bound_size=bound_size)
    pixels = subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(path), "-vf", "crop=2:2:320:180",
        "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ], check=True, capture_output=True).stdout
    assert count == window.frame_limit
    assert len(pixels) == count * 4 and max(pixels) < 16


@pytest.mark.parametrize("usage", [
    {"promptTokenCount": 1500},
    {"promptTokenCount": 1500, "totalTokenCount": 1500},
    {"promptTokenCount": 1500, "candidatesTokenCount": 0, "thoughtsTokenCount": 100},
    {"promptTokenCount": 1500, "thoughtsTokenCount": 100, "totalTokenCount": 1600},
    {"promptTokenCount": 1500, "candidatesTokenCount": None, "totalTokenCount": 1650},
    {"promptTokenCount": 1500, "candidatesTokenCount": 50, "thoughtsTokenCount": True},
    {"promptTokenCount": 1500, "candidatesTokenCount": 50, "thoughtsTokenCount": 100, "totalTokenCount": 1549},
    {"promptTokenCount": 1500, "candidatesTokenCount": 50},
])
def test_unconfirmed_usage_keeps_reservation_and_blocks_all_new_calls(tmp_path, usage):
    class IncompleteUsage(MockVertex):
        def generate(self, *args):
            return {**super().generate(*args), "usageMetadata": usage}

    video = tmp_path / "clip.mp4"
    video.touch()
    ledger = tmp_path / "requests.sqlite3"
    settings = Settings(budget_usd=.018)
    vertex = IncompleteUsage()
    gemini = BudgetedGemini(ledger, settings, vertex)
    body = {"generation": {"maxOutputTokens": 200}, "prompt": "0"}
    with pytest.raises(BudgetStop, match="usage"):
        gemini.call(settings.flash_model, body, video, 1)
    with sqlite3.connect(ledger) as connection:
        assert connection.execute("SELECT reserved_nanos, actual_nanos FROM calls").fetchone() == (15_550_500, None)
    for prompt in ("0", "1"):
        with pytest.raises(BudgetStop, match="unresolved billing"):
            BudgetedGemini(ledger, settings, vertex).call(settings.flash_model, {**body, "prompt": prompt}, video, 1)
    assert vertex.calls == 1


def test_missing_provider_bound_stops_before_authentication(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("Live client reached")

    monkeypatch.setattr(VertexClient, "prepare", unexpected)
    monkeypatch.setattr(VertexClient, "generate", unexpected)
    video = tmp_path / "clip.mp4"
    video.touch()
    settings = Settings(project="synthetic")
    gemini = BudgetedGemini(tmp_path / "requests.sqlite3", settings)
    with pytest.raises(BudgetStop, match="verified"):
        gemini.call(settings.flash_model, {"generation": {"maxOutputTokens": 200}}, video, 1)


@pytest.mark.parametrize(("model", "reserved"), [
    (Settings.flash_model, 1_574_364_000), (Settings.argon_model, 4_197_504_000),
])
def test_vertex_request_reserves_model_bound_before_mock_generation(tmp_path, monkeypatch, model, reserved):
    ledger = tmp_path / "requests.sqlite3"
    video = tmp_path / "clip.mp4"
    video.touch()
    auth = []

    def mock_generate(self, model, body, video):
        with sqlite3.connect(ledger) as db:
            assert db.execute("SELECT reserved_nanos, actual_nanos FROM calls").fetchone() == (reserved, None)
        return {"usageMetadata": {"promptTokenCount": 1500, "totalTokenCount": 1500}}

    monkeypatch.setattr(VertexClient, "prepare", lambda self: auth.append(True))
    monkeypatch.setattr(VertexClient, "generate", mock_generate)
    body = {"video": {"videoMetadata": {"fps": 1}}, "prompt": "synthetic",
            "generation": {"candidateCount": 1, "maxOutputTokens": 200}}
    settings = Settings(project="synthetic", mode="segment", budget_usd=1)
    with pytest.raises(BudgetStop, match="shared budget"):
        BudgetedGemini(ledger, settings).call(model, body, video, 1)
    assert not auth
    BudgetedGemini(ledger, replace(settings, budget_usd=6)).call(model, body, video, 1)
    assert auth == [True]


@pytest.mark.parametrize(("model", "location", "generation", "video_part"), [
    ("gemini-3.8-flash-other", "global", {}, {}),
    (Settings.flash_model, "unverified-region", {}, {}),
    (Settings.flash_model, "global", {"candidateCount": 2}, {}),
    (Settings.argon_model, "global", {"maxOutputTokens": 32769}, {}),
    (Settings.flash_model, "global", {}, {"mediaProcessing": "AGENTIC"}),
])
def test_vertex_does_not_certify_unsupported_requests(tmp_path, model, location, generation, video_part):
    client = VertexClient(Settings(project="synthetic", location=location))
    body = {"video": {"videoMetadata": {"fps": 1}, **video_part}, "prompt": "synthetic",
            "generation": {"candidateCount": 1, "maxOutputTokens": 200, **generation}}
    assert client.verified_token_bounds(model, body, tmp_path / "clip.mp4", 1) is None


def test_vertex_budget_rejects_unselected_argon_even_with_external_rate(tmp_path, monkeypatch):
    prices = tmp_path / "prices.toml"
    prices.write_text('\n'.join(f'[global."{model}"]\ninput = 0.01\noutput = 0.01'
                                for model in (Settings.flash_model, Settings.argon_model)), encoding="utf-8")
    video = tmp_path / "clip.mp4"
    video.touch()
    auth, sent = [], []
    monkeypatch.setattr(VertexClient, "prepare", lambda *args: auth.append(True))
    monkeypatch.setattr(VertexClient, "generate", lambda *args: sent.append(True) or {
        "usageMetadata": {"promptTokenCount": 1500, "totalTokenCount": 1600}})
    settings = Settings(project="synthetic", tier="cheap", pricing_file=str(prices), budget_usd=.02)
    ledger = tmp_path / "requests.sqlite3"
    gemini = BudgetedGemini(ledger, settings)
    for prompt in ("first", "second"):
        body = {"video": {"videoMetadata": {"fps": 1}}, "prompt": prompt,
                "generation": {"candidateCount": 1, "maxOutputTokens": 200}}
        with pytest.raises(BudgetStop, match="not enabled"):
            gemini.call(settings.argon_model, body, video, 1)
    assert not auth and not sent
    with sqlite3.connect(ledger) as db:
        assert db.execute("SELECT COUNT(*) FROM calls").fetchone() == (0,)


@pytest.mark.parametrize(("location", "host"), [
    ("global", "aiplatform.googleapis.com"), ("us", "aiplatform.us.rep.googleapis.com"),
    ("eu", "aiplatform.eu.rep.googleapis.com"),
])
def test_vertex_flash_posts_to_documented_endpoint(tmp_path, monkeypatch, location, host):
    video = tmp_path / "clip.mp4"
    video.touch()
    settings = Settings(project="synthetic", tier="cheap", location=location)
    gemini = BudgetedGemini(tmp_path / "requests.sqlite3", settings)
    urls = []

    def mock_open(request, timeout):
        urls.append(request.full_url)
        return BytesIO(b'{"usageMetadata":{"promptTokenCount":1500,"totalTokenCount":1600}}')

    monkeypatch.setattr(gemini.client, "prepare", lambda: None)
    monkeypatch.setattr(gemini.client._opener, "open", mock_open)
    body = request_for(Window(0, 10, 0, 10, 2), 20, LABELS, settings, settings.flash_model)
    gemini.call(settings.flash_model, body, video, 1)
    assert urls == [f"https://{host}/v1beta1/projects/synthetic/locations/{location}"
                    f"/publishers/google/models/{settings.flash_model}:generateContent"]


@pytest.mark.parametrize("override", [
    {"video": {"videoMetadata": {"fps": 0}}},
    {"video": {"videoMetadata": {"fps": True}}},
    {"video": {"videoMetadata": {"fps": float("nan")}}},
    {"prompt": None}, {"prompt": "  "}, {"tools": []},
    {"generation": {"thinkingConfig": {"thinkingLevel": "LOW", "unknown": 1}}},
    {"generation": {"thinkingConfig": {"thinkingLevel": "MINIMAL"}}},
    {"generation": {"mediaResolution": ["HIGH"]}},
    {"generation": {"responseMimeType": "application/json", "responseSchema": {
        "type": "OBJECT", "properties": {"result": {"type": "NUMBER", "unknown": 1}}}}},
])
def test_vertex_rejects_malformed_request_before_authentication(tmp_path, monkeypatch, override):
    def unexpected(*args):
        pytest.fail("Reached authentication or generation for an unsupported request")

    monkeypatch.setattr(VertexClient, "prepare", unexpected)
    monkeypatch.setattr(VertexClient, "generate", unexpected)
    video = tmp_path / "clip.mp4"
    video.touch()
    settings = Settings(project="synthetic", mode="segment")
    body = {"video": {"videoMetadata": {"fps": 1}}, "prompt": "synthetic", **override,
            "generation": {"candidateCount": 1, "maxOutputTokens": 200, **override.get("generation", {})}}
    gemini = BudgetedGemini(tmp_path / "requests.sqlite3", settings)
    with pytest.raises(BudgetStop, match="verified"):
        gemini.call(settings.argon_model, body, video, 1)


@pytest.mark.parametrize(("budget_jpy", "sends"), [(800, False), (828.04736, False), (829, True)])
def test_argon_budget_uses_shared_context_at_verification_a_limit(tmp_path, monkeypatch, budget_jpy, sends):
    video = tmp_path / "clip.mp4"
    video.touch()
    ledger = tmp_path / "requests.sqlite3"
    settings = Settings(project="synthetic", mode="segment", budget_jpy=budget_jpy, jpy_per_usd=190,
                        segment_argon_output_tokens=10240, segment_argon_thinking="LOW")
    gemini = BudgetedGemini(ledger, settings)
    auth = []

    def mock_generate(*args):
        with sqlite3.connect(ledger) as db:
            assert db.execute("SELECT reserved_nanos, actual_nanos FROM calls").fetchone() == (4_358_144_000, None)
        return {"usageMetadata": {"promptTokenCount": 1500, "totalTokenCount": 1600}}

    monkeypatch.setattr(gemini.client, "prepare", lambda: auth.append(True))
    monkeypatch.setattr(gemini.client, "generate", mock_generate)
    body = request_for(Window(0, 600, 0, 600, 1), 600, LABELS, settings, settings.argon_model)
    if sends:
        gemini.call(settings.argon_model, body, video, 1)
    else:
        with pytest.raises(BudgetStop, match="shared budget"):
            gemini.call(settings.argon_model, body, video, 1)
    assert auth == ([True] if sends else [])


@pytest.mark.parametrize(("input_rate", "output_rate", "reserved"), [
    ("0.01", "0.01", 4_197_504_000), ("5", "30", 5_247_880_000), ("30", "20", 31_457_280_000),
])
def test_argon_reservation_obeys_price_floor_and_custom_rates(tmp_path, monkeypatch, input_rate, output_rate, reserved):
    video = tmp_path / "clip.mp4"
    video.touch()
    prices = tmp_path / "prices.toml"
    prices.write_text(f'[global."{Settings.flash_model}"]\ninput = 1.5\noutput = 7.5\n'
                      f'[global."{Settings.argon_model}"]\ninput = {input_rate}\noutput = {output_rate}\n',
                      encoding="utf-8")
    ledger = tmp_path / "requests.sqlite3"
    settings = Settings(project="synthetic", mode="segment", budget_usd=40, budget_jpy=8000, pricing_file=str(prices))
    gemini = BudgetedGemini(ledger, settings)
    monkeypatch.setattr(gemini.client, "prepare", lambda: None)
    monkeypatch.setattr(gemini.client, "generate", lambda *args: {
        "usageMetadata": {"promptTokenCount": 1500, "totalTokenCount": 1600}})
    body = {"video": {"videoMetadata": {"fps": 1}}, "prompt": "synthetic",
            "generation": {"candidateCount": 1, "maxOutputTokens": 200}}
    gemini.call(settings.argon_model, body, video, 1)
    with sqlite3.connect(ledger) as db:
        assert db.execute("SELECT reserved_nanos FROM calls").fetchone() == (reserved,)


@pytest.mark.parametrize(("ledger_version", "usage"), [
    (0, {"promptTokenCount": 1500}),
    (0, {"promptTokenCount": 1500, "totalTokenCount": 1500}),
    (1, {"promptTokenCount": 1500, "totalTokenCount": 1500}),
])
def test_older_ledger_reopens_incomplete_settlement(tmp_path, ledger_version, usage):
    video = tmp_path / "clip.mp4"
    video.touch()
    ledger = tmp_path / "requests.sqlite3"
    settings = Settings()
    vertex = MockVertex()
    gemini = BudgetedGemini(ledger, settings, vertex)
    body = {"generation": {"maxOutputTokens": 200}, "prompt": "previous"}
    request = key_for([gemini.scope, settings.flash_model, body, digest(video)])
    with sqlite3.connect(ledger) as db:
        db.execute(f"PRAGMA user_version = {ledger_version}")
        db.execute("INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?, ?)", (
            request, settings.flash_model, 15_600_000, 2_250_000, 1500, 0,
            json.dumps({
                "usageMetadata": usage,
                "candidates": [{"content": {"parts": [{"text": "{}"}]}}],
            }),
        ))
    for prompt in ("previous", "new"):
        with pytest.raises(BudgetStop, match="unresolved billing"):
            BudgetedGemini(ledger, settings, vertex).call(settings.flash_model, {**body, "prompt": prompt}, video, 1)
    with sqlite3.connect(ledger) as db:
        assert db.execute("SELECT reserved_nanos, actual_nanos FROM calls").fetchone() == (15_600_000, None)
    assert vertex.calls == 0


def test_total_usage_can_account_for_omitted_thinking_count(tmp_path):
    class TotalUsage(MockVertex):
        def generate(self, *args):
            return {**super().generate(*args), "usageMetadata": {
                "promptTokenCount": 1500, "candidatesTokenCount": 50, "totalTokenCount": 1650,
            }}

    video = tmp_path / "clip.mp4"
    video.touch()
    ledger = tmp_path / "requests.sqlite3"
    settings = Settings()
    gemini = BudgetedGemini(ledger, settings, TotalUsage())
    gemini.call(settings.flash_model, {"generation": {"maxOutputTokens": 200}}, video, 1)
    with sqlite3.connect(ledger) as db:
        assert db.execute("SELECT prompt_tokens, output_tokens, actual_nanos FROM calls").fetchone() == (
            1500, 150, 3_375_000)


def test_short_final_audit_cannot_extend_timeline(tmp_path, monkeypatch):
    calls = []

    def observe(video, source, window, model, *args):
        calls.append(window)
        return Observation(window, model, window.crop is not None, [Span(window.start, window.end, "waiting")],
                           {"left": [], "right": []})

    monkeypatch.setattr("tas_proto.elemental.__main__.observe", observe)
    video = tmp_path / "input.mp4"
    video.touch()
    output = tmp_path / "output"
    run(video, LABELS, output, tmp_path / "cache", Settings(tier="cheap", audit_fraction=1), 10.1, gemini=object())
    timeline = json.loads((output / "timeline.json").read_text())["main"]
    assert timeline == [{"start_s": 0, "end_s": 10.1, "label": "waiting", "needs_review": False}]
    assert all(window.core_start < window.core_end <= 10.1 for window in calls)


@pytest.mark.parametrize("unexpected_error", [False, True])
def test_invalid_usage_stops_run_and_saves_reason(tmp_path, monkeypatch, unexpected_error):
    class InvalidUsage(MockVertex):
        def generate(self, *args):
            if unexpected_error:
                raise TypeError("Malformed synthetic response")
            return {**super().generate(*args), "usageMetadata": {
                "promptTokenCount": 1500, "candidatesTokenCount": None,
            }}

    video = tmp_path / "input.mp4"
    video.touch()
    output = tmp_path / "output"
    cache = tmp_path / "cache"
    cache.mkdir()
    settings = Settings()
    monkeypatch.setattr("tas_proto.elemental.observe.render", lambda *args, **kwargs: (video, 6))
    error = TypeError if unexpected_error else BudgetStop
    reason = ("Malformed synthetic response" if unexpected_error else
              "Provider usage is incomplete or invalid. The request reservation is retained.")
    with pytest.raises(error, match=reason):
        run(video, LABELS, output, cache, settings, 3,
            gemini=BudgetedGemini(cache / "requests.sqlite3", settings, InvalidUsage()))
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["status"] == "stopped"
    assert manifest["reason"] == reason


@pytest.mark.parametrize(("count", "expected"), [(10, {1, 2}), (11, {0, 1, 2})])
def test_argon_fraction_uses_all_candidate_windows_and_rounds_up(count, expected):
    difficult = Candidate(5, "waiting", "walking", ("low_confidence",))
    clear = replace(difficult, reasons=())
    checks = [Check(0, 10, (difficult if i < 3 else clear,)) for i in range(count)]
    audits = [Check(0, 10, (), True)] * 10
    flash = observation([Span(0, 5, "waiting"), Span(5, 10, "walking")], zoom=True)
    settings = Settings()
    assert argon_checks(checks + audits, [flash] * (count + len(audits)), settings) == expected
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "候補を含む窓の総数に既定の20%を掛け、端数を切り上げ" in readme


@pytest.mark.parametrize(("tier", "expected_models"), [
    ("cheap", {Settings.flash_model}),
    ("standard", {Settings.flash_model, Settings.argon_model}),
    ("full", {Settings.flash_model, Settings.argon_model}),
])
def test_all_tiered_levels_complete_end_to_end_with_mock_vertex(tmp_path, monkeypatch, tier, expected_models):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"source")

    def fake_render(_v, _s, window, cache_dir, **kw):
        cache_dir.mkdir(parents=True, exist_ok=True)
        clip = cache_dir / f"clip-{window.pass_index}-{window.start}-{window.end}-{bool(window.crop)}.mp4"
        clip.write_bytes(f"{window}".encode())
        return clip, window.frame_limit

    monkeypatch.setattr("tas_proto.elemental.observe.render", fake_render)

    class TieredVertex:
        def __init__(self):
            self.models = []

        def prepare(self):
            pass

        def verified_token_bounds(self, model, body, clip, frames):
            return estimate_input_tokens(frames, body), body["generation"]["maxOutputTokens"]

        def generate(self, model, body, clip):
            self.models.append(model)
            zoom = "Both panels" in body["prompt"]
            if zoom:
                # 10s zoom at 10 fps = 100 frames
                spans = [{"startFrame": 0, "endFrame": 50, "label": "waiting", "confidence": .95},
                         {"startFrame": 50, "endFrame": 100, "label": "walking", "confidence": .95}]
            else:
                # 20s coarse at 2 fps = 40 frames; disagree slightly on second pass so Argon zoom is selected
                cut = 20 if len(self.models) == 1 else 21
                spans = [{"startFrame": 0, "endFrame": cut, "label": "waiting", "confidence": .9},
                         {"startFrame": cut, "endFrame": 40, "label": "walking", "confidence": .9}]
            return {
                "usageMetadata": {"promptTokenCount": 1500, "candidatesTokenCount": 80, "thoughtsTokenCount": 20},
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps({
                    "main": spans, "left": [], "right": [],
                })}]}}],
            }

    settings = Settings(tier=tier, audit_fraction=0, argon_fraction=0.5, budget_usd=50, budget_jpy=10000)
    output, cache = tmp_path / f"out-{tier}", tmp_path / f"cache-{tier}"
    cache.mkdir()
    vertex = TieredVertex()
    run(video, LABELS, output, cache, settings, 20, BudgetedGemini(cache / "requests.sqlite3", settings, vertex))
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["tier"] == tier
    assert set(vertex.models) == expected_models
    timeline = json.loads((output / "timeline.json").read_text())
    assert timeline["main"][0]["start_s"] == 0 and timeline["main"][-1]["end_s"] == 20
    assert (output / "timeline.csv").is_file() and (output / "micro_events.csv").is_file()


def test_tiered_plan_reports_send_order_reservations_and_location_certification():
    from tas_proto.elemental.__main__ import plan

    settings = Settings(tier="full", coarse_output_tokens=12288, zoom_output_tokens=4096,
                        budget_jpy=900, jpy_per_usd=170, budget_usd=100)
    report = plan(settings, 120)
    assert report["mode"] == "tiered"
    assert report["output_token_limits"] == {"coarse": 12288, "zoom": 4096}
    assert report["certified_for_vertex"] is True
    assert report["fits_budget"] is False
    # Argon coarse single reservation: ((1_048_576 - 12_288) * 4 + 12_288 * 20) / 1e6 = 4.390912
    assert report["max_single_reservation_usd"] == pytest.approx(4.390912)
    assert report["required_budget_usd"] > report["max_single_reservation_usd"]
    stages = [(item["stage"], item["model"]) for item in report["send_order"]]
    assert stages == [
        ("coarse", settings.flash_model),
        ("coarse", settings.argon_model),
        ("flash_checks", settings.flash_model),
        ("argon_checks", settings.argon_model),
    ]
    regional = Settings(tier="cheap", location="asia-northeast1")
    assert plan(regional, 60)["certified_for_vertex"] is False


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"coarse_output_tokens": 0}, "coarse_output_tokens"),
    ({"coarse_output_tokens": True}, "coarse_output_tokens"),
    ({"tier": "full", "coarse_output_tokens": 32769}, "coarse_output_tokens"),
    ({"tier": "standard", "argon_fraction": 0.2, "zoom_output_tokens": 32769}, "zoom_output_tokens"),
    ({"tier": "cheap", "coarse_output_tokens": 65537}, "coarse_output_tokens"),
    ({"mode": "segment", "segment_argon_output_tokens": 32769}, "segment_argon_output_tokens"),
    ({"mode": "segment", "segment_flash_output_tokens": 65537}, "segment_flash_output_tokens"),
    ({"mode": "segment", "segment_include_hands": "false"}, "Boolean"),
])
def test_output_token_and_boolean_settings_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Settings(**kwargs).validate()


def test_vertex_prepare_reports_missing_gcloud_cli(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("gcloud")

    monkeypatch.setattr("tas_proto.elemental.gemini.subprocess.run", missing)
    with pytest.raises(RuntimeError, match="gcloud CLI not found"):
        VertexClient(Settings(project="synthetic")).prepare()
