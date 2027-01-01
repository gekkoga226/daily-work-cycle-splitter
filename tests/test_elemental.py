import json
import shutil
import sqlite3
import subprocess
from dataclasses import replace

import pytest

from tas_proto.elemental.__main__ import run, scans
from tas_proto.elemental.config import Settings
from tas_proto.elemental.evaluate import match_boundaries, score
from tas_proto.elemental.gemini import BudgetedGemini, BudgetStop
from tas_proto.elemental.media import Window
from tas_proto.elemental.observe import Observation, Span
from tas_proto.elemental.timeline import extract_candidates, integrate, plan_checks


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
    with pytest.raises(BudgetStop, match="shared budget"):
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
