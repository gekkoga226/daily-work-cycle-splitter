import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from tas_proto.elemental.__main__ import plan, run
from tas_proto.elemental.config import Settings, load_settings
from tas_proto.elemental.gemini import BudgetedGemini, BudgetStop, estimate_input_tokens
from tas_proto.elemental.observe import Observation, Span, spans_from
from tas_proto.elemental.segment import Split, argon_windows, coarse_windows, segment_anomalies


LABELS = {"unknown": "Hidden", "waiting": "Pausing", "walking": "Walking", "rework": "Correcting"}


class SegmentVertex:
    def __init__(self):
        self.requests = []

    def prepare(self):
        pass

    def verified_token_bounds(self, model, body, video, frames):
        return estimate_input_tokens(frames, body), body["generation"]["maxOutputTokens"]

    def generate(self, model, body, video):
        fps = body["video"]["videoMetadata"]["fps"]
        self.requests.append((model, fps))

        def span(start, end, label, confidence):
            return {"startFrame": start, "endFrame": end, "label": label, "confidence": confidence}

        if model == Settings.flash_model:
            result = {"splitFrame": 5, "main": [span(0, 10, "walking", 1)]}
        elif len(self.requests) == 2:
            result = {"main": [span(0, 34, "waiting", .9), span(34, 37, "rework", .9), span(37, 50, "waiting", .9)],
                      "left": [span(36, 42, "rework", .9)], "right": []}
        else:
            result = {"main": [span(0, 10, "waiting", .95), span(10, 13, "rework", .95),
                               span(13, 25, "waiting", .95), span(27, 53, "walking", .95)],
                      "left": [span(12, 18, "rework", .95)], "right": []}
        return {"usageMetadata": {"promptTokenCount": 1500, "candidatesTokenCount": 100, "thoughtsTokenCount": 30},
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(result)}]}}]}


@pytest.fixture
def input_video(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg unavailable")
    path = tmp_path / "input.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=d=80:s=160x90:r=2",
                    "-c:v", "libx264", str(path)], check=True)
    return path


def test_segment_pipeline_uses_flash_only_for_cut_and_reconciles_argon(input_video):
    settings = Settings(mode="segment", tier="cheap")
    output, cache = input_video.parent / "output", input_video.parent / "cache"
    cache.mkdir()
    vertex = SegmentVertex()
    gemini = BudgetedGemini(cache / "requests.sqlite3", settings, vertex)
    run(input_video, LABELS, output, cache, settings, 80, gemini)

    assert vertex.requests == [(settings.flash_model, .125), (settings.argon_model, 1), (settings.argon_model, 1)]
    chunks = json.loads((output / "chunks.json").read_text())
    assert [(w["start"], w["end"], w["core_start"], w["core_end"]) for w in chunks] == [
        (0, 55, 0, 40), (25, 80, 40, 80)]
    timeline = json.loads((output / "timeline.json").read_text())
    assert [(r["start_s"], r["end_s"], r["label"]) for r in timeline["main"]] == [
        (0, 35, "waiting"), (35, 38, "rework"), (38, 50, "waiting"), (50, 52, "unknown"),
        (52, 78, "walking"), (78, 80, "unknown")]
    assert [(r["start_s"], r["end_s"], r["hand"]) for r in timeline["micro_events"]] == [(37, 43, "left")]
    assert json.loads((output / "segment_anomalies.json").read_text()) == []
    assert (output / "timeline.csv").is_file()
    assert (output / "micro_events.csv").is_file()


def test_segment_stops_before_argon_when_reservation_reaches_cap(input_video):
    settings = Settings(mode="segment", budget_usd=.06)
    root = input_video.parent
    cache = root / "cache"
    cache.mkdir()
    vertex = SegmentVertex()
    with pytest.raises(BudgetStop, match="shared budget"):
        run(input_video, LABELS, root / "output", cache, settings, 80,
            BudgetedGemini(cache / "requests.sqlite3", settings, vertex))
    assert vertex.requests == [(settings.flash_model, .125)]
    assert json.loads((root / "output" / "run.json").read_text())["status"] == "stopped"


def test_segment_settings_cap_overlapping_windows_and_plan(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text('mode = "tiered"\nsegment_flash_fps = 0.25\nsegment_max_s = 1500\n', encoding="utf-8")
    monkeypatch.setenv("TAS_SEGMENT_ARGON_FPS", "2")
    monkeypatch.setenv("TAS_SEGMENT_OVERLAP_S", "20")
    settings = load_settings(config, None, "segment")
    coarse = coarse_windows(settings, 4800)
    assert all(window.fps == .25 for window in coarse)
    splits = [Split(window, (window.start + window.end) / 2, "STOP") for window in coarse]
    argon = argon_windows(splits, 4800, settings)
    assert argon[0].start == 0 and argon[-1].end == 4800
    assert all(window.fps == 2 and window.end - window.start <= 1500 for window in argon)
    assert all(a.end - b.start == 20 and a.core_end == b.core_start for a, b in zip(argon, argon[1:]))
    assert plan(settings, 4800, LABELS)["max_argon_calls"] == len(argon)
    with pytest.raises(ValueError, match="requires Vertex AI global"):
        replace(settings, location="us-central1").validate()


def test_segment_anomalies_require_visible_argon_transition_and_record_failures():
    settings = Settings(mode="segment")
    coarse = coarse_windows(settings, 80)[0]
    split = Split(coarse, 40, "STOP")
    lw, rw = argon_windows([split], 80, settings)
    left = Observation(lw, settings.argon_model, False, [Span(0, 55, "waiting")], {})
    right = Observation(rw, settings.argon_model, False, [], {}, finish_reason="MAX_TOKENS")
    anomalies = segment_anomalies([split], [left, right], settings)
    assert anomalies == [
        {"reason": "argon_response_unavailable", "start_s": 40, "end_s": 80,
         "finish_reason": "MAX_TOKENS", "needs_review": True},
        {"reason": "no_argon_transition_near_flash_split", "time_s": 40, "radius_s": 15, "needs_review": True},
    ]
    assert segment_anomalies([Split(coarse, None, "INVALID_SPLIT")], [left], settings)[0]["reason"] == (
        "flash_split_unavailable")


@pytest.mark.parametrize(("right_cut", "middle"), [
    (42, [(39, 42, "unknown")]),
    (40, []),
])
def test_segment_reconciles_transition_as_a_pair(tmp_path, monkeypatch, right_cut, middle):
    settings = Settings(mode="segment")
    video = tmp_path / "input.mp4"
    video.touch()
    output = tmp_path / "output"
    monkeypatch.setattr("tas_proto.elemental.__main__.propose_split",
                        lambda video, source, window, *args: Split(window, 40, "STOP"))

    def observe(video, source, window, model, *args):
        cut = right_cut if window.start else 39
        before, after = (.8, .95) if window.start else (.95, .8)
        return Observation(window, model, False, [
            Span(window.start, cut, "waiting", before), Span(cut, window.end, "walking", after),
        ], {"left": [], "right": []})

    monkeypatch.setattr("tas_proto.elemental.__main__.observe", observe)
    run(video, LABELS, output, tmp_path / "cache", settings, 80, gemini=object())
    rows = json.loads((output / "timeline.json").read_text())["main"]
    assert rows[0]["start_s"] == 0 and rows[-1]["end_s"] == 80
    assert rows[0]["label"] == "waiting" and rows[-1]["label"] == "walking"
    assert all(a["end_s"] == b["start_s"] for a, b in zip(rows, rows[1:]))
    assert [(r["start_s"], r["end_s"], r["label"]) for r in rows[1:-1]] == middle
    anomalies = json.loads((output / "segment_anomalies.json").read_text())
    if middle:
        assert rows[1]["needs_review"]
        assert any(r.get("start_s") == 39 and r.get("end_s") == 42 and r["needs_review"] for r in anomalies)
    else:
        assert 39 <= rows[0]["end_s"] <= 40
        assert anomalies == []


def test_segment_marks_unsupported_reversal_at_seam(tmp_path, monkeypatch):
    settings = Settings(mode="segment")
    video = tmp_path / "input.mp4"
    video.touch()
    output = tmp_path / "output"
    monkeypatch.setattr("tas_proto.elemental.__main__.propose_split",
                        lambda video, source, window, *args: Split(window, 40, "STOP"))

    def observe(video, source, window, model, *args):
        main = ([Span(0, 39, "waiting"), Span(39, 40, "walking")] if not window.start else
                [Span(40, 42, "waiting"), Span(42, 80, "walking")])
        return Observation(window, model, False, main, {"left": [], "right": []})

    monkeypatch.setattr("tas_proto.elemental.__main__.observe", observe)
    run(video, LABELS, output, tmp_path / "cache", settings, 80, gemini=object())
    rows = json.loads((output / "timeline.json").read_text())["main"]
    assert [r["label"] for r in rows] == ["waiting", "unknown", "walking"]
    assert any(r["reason"] == "unsupported_merged_transition" and r["time_s"] == 40
               for r in json.loads((output / "segment_anomalies.json").read_text()))


@pytest.fixture
def integrate_segment_replies(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    video.touch()
    output = tmp_path / "output"
    monkeypatch.setattr("tas_proto.elemental.__main__.propose_split",
                        lambda video, source, window, *args: Split(window, 40, "STOP"))

    def integrate_replies(left, right, hand=None, fps=1):
        def observe(video, source, window, model, *args):
            spans = right if window.start else left
            hands = {"left": [], "right": []}
            main = spans
            if hand:
                hands[hand] = spans
                main = ([Span(0, 40, "waiting"), Span(40, 55, "walking")] if not window.start else
                        [Span(25, 40, "waiting"), Span(40, 80, "walking")])
            return Observation(window, model, False, main, hands)

        monkeypatch.setattr("tas_proto.elemental.__main__.observe", observe)
        settings = Settings(mode="segment", segment_argon_fps=fps)
        run(video, LABELS, output, tmp_path / "cache", settings, 80, gemini=object())
        timeline = json.loads((output / "timeline.json").read_text())
        anomalies = json.loads((output / "segment_anomalies.json").read_text())
        return timeline, [item for item in anomalies if item.get("reason") != "no_argon_transition_near_flash_split"]

    return integrate_replies


@pytest.mark.parametrize(("seam", "hand", "low_confidence"), [
    (38, None, False), (41, None, False), (45, None, False),
    (41, "left", False), (41, "right", False), (41, None, True),
])
def test_segment_checks_unsupported_handoff_away_from_planned_cut(
        integrate_segment_replies, seam, hand, low_confidence):
    left = [Span(0, seam - 2, "waiting"), Span(seam - 2, seam, "walking")]
    right = [Span(seam, seam + 2, "waiting"), Span(seam + 2, 80, "walking")]
    if low_confidence:
        left.append(Span(seam, 55, "walking", .5))
        right.insert(0, Span(25, seam, "waiting", .5))
    timeline, anomalies = integrate_segment_replies(left, right, hand)
    rows = timeline["micro_events" if hand else "main"]
    assert [(r["start_s"], r["end_s"], r["label"], r["needs_review"]) for r in rows] == [
        (0, seam - 2, "waiting", False), (seam - 2, seam + 2, "unknown", True),
        (seam + 2, 80, "walking", False),
    ]
    expected = {"reason": "unsupported_merged_transition", "time_s": seam,
                "start_s": seam - 2, "end_s": seam + 2, "needs_review": True}
    if hand:
        expected["hand"] = hand
    assert anomalies == [expected]


@pytest.mark.parametrize(("right_frame", "expected"), [
    (44, [(0, 39.333333, "waiting"), (39.333333, 80, "walking")]),
    (45, [(0, 39.333333, "waiting"), (39.333333, 40, "unknown"), (40, 80, "walking")]),
])
def test_segment_compares_frame_differences_after_rounding(integrate_segment_replies, right_frame, expected):
    settings = Settings(mode="segment", segment_argon_fps=3)
    left, right = argon_windows([Split(coarse_windows(settings, 80)[0], 40, "STOP")], 80, settings)

    def reply(window, frame):
        spans = [{"startFrame": start, "endFrame": end, "label": label, "confidence": 1}
                 for start, end, label in ((0, frame, "waiting"), (frame, window.frame_limit, "walking"))]
        return spans_from(spans, window, window.frame_limit, LABELS)

    timeline, anomalies = integrate_segment_replies(reply(left, 118), reply(right, right_frame), fps=3)
    assert [(r["start_s"], r["end_s"], r["label"]) for r in timeline["main"]] == expected
    assert bool(anomalies) == (right_frame == 45)


def test_segment_retains_observed_transition_during_off_schedule_handoff(integrate_segment_replies):
    timeline, anomalies = integrate_segment_replies(
        [Span(0, 41, "waiting")],
        [Span(25, 41, "waiting"), Span(41, 80, "walking")],
    )
    assert [(r["start_s"], r["end_s"], r["label"], r["needs_review"]) for r in timeline["main"]] == [
        (0, 41, "waiting", False), (41, 80, "walking", False),
    ]
    assert anomalies == []


def test_readme_limits_the_segment_planning_rate_to_segment_mode():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "区間分析（`--mode segment`）の `--plan` は、1フレームあたり1,120トークン" in readme
    assert "通常モード（`--mode tiered`）の試算は高解像度で285、それ以外で75トークン" in readme


def test_segment_keeps_agreement_between_separate_short_actions(integrate_segment_replies):
    timeline, anomalies = integrate_segment_replies(
        [Span(0, 26, "waiting"), Span(26, 27, "walking"), Span(27, 55, "waiting")],
        [Span(25, 53, "waiting"), Span(53, 54, "walking"), Span(54, 80, "waiting")],
    )
    assert [(r["start_s"], r["end_s"], r["label"], r["needs_review"]) for r in timeline["main"]] == [
        (0, 26, "waiting", False), (26, 27, "unknown", True), (27, 53, "waiting", False),
        (53, 54, "unknown", True), (54, 80, "waiting", False),
    ]
    assert [(r["start_s"], r["end_s"]) for r in anomalies] == [(26, 27), (53, 54)]
    assert all(r["needs_review"] for r in anomalies)


@pytest.mark.parametrize(("right_cut", "right_label", "unknown_end"), [
    (42, "rework", 55),
    (27, "walking", 27),
])
def test_segment_checks_disagreement_from_before_the_overlap(
        integrate_segment_replies, right_cut, right_label, unknown_end):
    timeline, anomalies = integrate_segment_replies(
        [Span(0, 24, "waiting"), Span(24, 55, "walking")],
        [Span(25, right_cut, "waiting"), Span(right_cut, 80, right_label)],
    )
    assert [(r["start_s"], r["end_s"], r["label"]) for r in timeline["main"]] == [
        (0, 24, "waiting"), (24, 25, "walking"), (25, unknown_end, "unknown"), (unknown_end, 80, right_label),
    ]
    assert timeline["main"][2]["needs_review"]
    assert [(r["start_s"], r["end_s"]) for r in anomalies] == [(25, unknown_end)]


@pytest.mark.parametrize("hand", ["left", "right"])
def test_segment_flags_hand_conflict_without_creating_events_in_gaps(integrate_segment_replies, hand):
    timeline, anomalies = integrate_segment_replies(
        [Span(30, 39, "waiting"), Span(39, 55, "rework", object="lever")],
        [Span(30, 42, "waiting"), Span(42, 72, "rework", object="lever")], hand,
    )
    assert [(r["start_s"], r["end_s"], r["label"]) for r in timeline["main"]] == [
        (0, 40, "waiting"), (40, 80, "walking"),
    ]
    assert timeline["micro_events"] == [
        {"start_s": 30, "end_s": 39, "label": "waiting", "needs_review": False,
         "hand": hand, "object": "", "position": ""},
        {"start_s": 39, "end_s": 42, "label": "unknown", "needs_review": True,
         "hand": hand, "object": "", "position": ""},
        {"start_s": 42, "end_s": 72, "label": "rework", "needs_review": False,
         "hand": hand, "object": "lever", "position": ""},
    ]
    assert [(r["start_s"], r["end_s"], r["hand"], r["needs_review"]) for r in anomalies] == [(39, 42, hand, True)]


def test_segment_omit_hands_switches_prompt_schema_and_pipeline(tmp_path, monkeypatch):
    from tas_proto.elemental.gemini import VertexClient
    from tas_proto.elemental.media import Window
    from tas_proto.elemental.observe import request_for

    default_settings = Settings(project="synthetic", mode="segment")
    omit_settings = Settings(project="synthetic", mode="segment", segment_include_hands=False,
                             segment_argon_output_tokens=8192, segment_argon_thinking="LOW")
    window = Window(0, 60, 0, 60, 1.0)
    default_body = request_for(window, 60, LABELS, default_settings, default_settings.argon_model)
    omit_body = request_for(window, 60, LABELS, omit_settings, omit_settings.argon_model)

    assert set(default_body["generation"]["responseSchema"]["properties"]) == {"main", "left", "right"}
    assert default_body["generation"]["responseSchema"]["required"] == ["main", "left", "right"]
    assert "For left and right separately" in default_body["prompt"]

    assert set(omit_body["generation"]["responseSchema"]["properties"]) == {"main"}
    assert omit_body["generation"]["responseSchema"]["required"] == ["main"]
    assert "For left and right separately" not in omit_body["prompt"]
    assert "omit" in omit_body["prompt"].lower() or "do not include separate left or right" in omit_body["prompt"].lower()
    assert omit_body["generation"]["maxOutputTokens"] == 8192
    assert VertexClient(omit_settings).verified_token_bounds(
        omit_settings.argon_model, omit_body, tmp_path / "clip.mp4", 60,
    ) == (1_048_576, 8192)

    # In tiered mode, segment_include_hands=False must not omit hands.
    tiered_body = request_for(Window(0, 10, 0, 10, 2.0), 20, LABELS,
                              Settings(mode="tiered", segment_include_hands=False), Settings.flash_model)
    assert set(tiered_body["generation"]["responseSchema"]["properties"]) >= {"main", "left", "right"}

    # End-to-end run with main-only JSON response (no left/right keys in reply).
    video = tmp_path / "input.mp4"
    video.write_bytes(b"source")

    def fake_render(_v, _s, w, cache_dir, **kw):
        cache_dir.mkdir(parents=True, exist_ok=True)
        clip = cache_dir / f"clip-{w.start}-{w.end}-{w.fps}.mp4"
        clip.write_bytes(f"{w}".encode())
        return clip, w.frame_limit

    monkeypatch.setattr("tas_proto.elemental.segment.render", fake_render)
    monkeypatch.setattr("tas_proto.elemental.observe.render", fake_render)

    class MainOnlyVertex:
        def __init__(self):
            self.bodies = []

        def prepare(self):
            pass

        def verified_token_bounds(self, model, body, clip, frames):
            return estimate_input_tokens(frames, body), body["generation"]["maxOutputTokens"]

        def generate(self, model, body, clip):
            self.bodies.append((model, body))
            if model == Settings.flash_model:
                payload = {"splitFrame": 5}
            elif len(self.bodies) == 2:
                payload = {"main": [
                    {"startFrame": 0, "endFrame": 40, "label": "waiting", "confidence": .95},
                    {"startFrame": 40, "endFrame": 55, "label": "walking", "confidence": .95},
                ]}
            else:
                payload = {"main": [
                    {"startFrame": 0, "endFrame": 15, "label": "waiting", "confidence": .95},
                    {"startFrame": 15, "endFrame": 55, "label": "walking", "confidence": .95},
                ]}
            return {
                "usageMetadata": {"promptTokenCount": 1500, "candidatesTokenCount": 60, "thoughtsTokenCount": 10},
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(payload)}]}}],
            }

    output, cache = tmp_path / "out", tmp_path / "cache"
    cache.mkdir()
    vertex = MainOnlyVertex()
    run(video, LABELS, output, cache, replace(omit_settings, budget_usd=50, budget_jpy=10000), 80,
        BudgetedGemini(cache / "requests.sqlite3", replace(omit_settings, budget_usd=50, budget_jpy=10000), vertex))
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["segment_include_hands"] is False
    timeline = json.loads((output / "timeline.json").read_text())
    assert [(r["start_s"], r["end_s"], r["label"]) for r in timeline["main"]] == [
        (0, 40, "waiting"), (40, 80, "walking")]
    assert timeline["micro_events"] == []
    assert (output / "micro_events.csv").read_text().splitlines() == ["start_s,end_s,label,needs_review,hand,object,position"]
    assert json.loads((output / "segment_anomalies.json").read_text()) == []


def test_segment_plan_matches_send_order_vertex_reservations_and_output_limits(tmp_path, monkeypatch):
    import sqlite3
    from tas_proto.elemental.gemini import VertexClient
    from tas_proto.elemental.media import Window
    from tas_proto.elemental.observe import request_for

    # Reproduce Verification A (10 min, 190 JPY/USD, 900 JPY budget, Argon max output 10,240).
    settings = Settings(
        project="synthetic", mode="segment", budget_jpy=900, jpy_per_usd=190, budget_usd=100,
        segment_flash_output_tokens=2048, segment_argon_output_tokens=10240, segment_argon_thinking="LOW",
    )
    report = plan(settings, 600, LABELS)
    assert "reservation_usd" not in report and "reservation_jpy" not in report
    assert report["segment_include_hands"] is True
    assert report["output_token_limits"] == {"flash": 2048, "argon": 10240}
    assert report["flash_calls"] == 1 and report["max_argon_calls"] == 2
    assert report["max_single_reservation_usd"] == pytest.approx(4.358144)
    assert report["max_single_reservation_jpy"] == pytest.approx(828.05)
    assert report["required_budget_usd"] > report["max_single_reservation_usd"]
    assert report["required_budget_jpy"] > 900
    assert report["fits_budget"] is False
    assert [step["stage"] for step in report["send_order"]] == ["flash_splits", "argon_segments"]
    assert report["send_order"][0]["single_reservation_usd"] == pytest.approx(1.588224)
    assert report["send_order"][1]["single_reservation_usd"] == pytest.approx(4.358144)
    assert report["send_order"][0]["fits_budget"] is True
    assert report["send_order"][1]["fits_budget"] is False

    # Raising budget above required_budget_jpy makes fits_budget True.
    enough = replace(settings, budget_jpy=report["required_budget_jpy"] + 1)
    assert plan(enough, 600, LABELS)["fits_budget"] is True

    # Lowering Argon output limit updates both --plan reservation and actual VertexClient SQLite reservation identically.
    smaller = replace(settings, segment_argon_output_tokens=4096, budget_jpy=5000, budget_usd=30)
    smaller_report = plan(smaller, 600, LABELS)
    expected_argon_usd = ((1_048_576 - 4096) * 4 + 4096 * 20) / 1_000_000
    assert smaller_report["max_single_reservation_usd"] == pytest.approx(expected_argon_usd)

    video = tmp_path / "clip.mp4"
    video.touch()
    ledger = tmp_path / "requests.sqlite3"
    gemini = BudgetedGemini(ledger, smaller)
    monkeypatch.setattr(gemini.client, "prepare", lambda: None)
    monkeypatch.setattr(gemini.client, "generate", lambda *args: {
        "usageMetadata": {"promptTokenCount": 1500, "totalTokenCount": 1600}})
    body = request_for(Window(0, 60, 0, 60, 1), 60, LABELS, smaller, smaller.argon_model)
    gemini.call(smaller.argon_model, body, video, 60)
    with sqlite3.connect(ledger) as db:
        reserved_nanos = db.execute("SELECT reserved_nanos FROM calls").fetchone()[0]
    assert reserved_nanos / 10**9 == pytest.approx(smaller_report["max_single_reservation_usd"])


def test_segment_plan_cli_and_env_overrides_for_hands_and_output_limits(tmp_path, monkeypatch):
    import sys
    from tas_proto.elemental.__main__ import main

    video = tmp_path / "dummy.mp4"
    video.touch()
    labels_file = tmp_path / "labels.json"
    labels_file.write_text(json.dumps(LABELS), encoding="utf-8")
    output = tmp_path / "plan-out"
    monkeypatch.setattr("tas_proto.elemental.__main__.duration_of", lambda _path: 600.0)
    monkeypatch.setenv("TAS_SEGMENT_INCLUDE_HANDS", "true")
    monkeypatch.setattr(sys, "argv", [
        "tas_proto.elemental", str(video), "--labels", str(labels_file), "--output", str(output),
        "--mode", "segment", "--no-segment-include-hands",
        "--segment-flash-output-tokens", "1024", "--segment-argon-output-tokens", "6555", "--plan",
    ])
    assert main() == 0
    saved = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    assert saved["segment_include_hands"] is False
    assert saved["output_token_limits"] == {"flash": 1024, "argon": 6555}
    assert saved["max_single_reservation_usd"] == pytest.approx(((1_048_576 - 6555) * 4 + 6555 * 20) / 1_000_000)


def test_segment_hand_merge_isolated_is_consistent_at_3fps():
    from tas_proto.elemental.media import Window
    from tas_proto.elemental.segment import merge_overlap

    # At 3 fps, two spans separated by exactly 1 frame must never be treated as isolated regardless of phase.
    lw = Window(0, 60, 0, 40, 3)
    rw = Window(25, 80, 40, 80, 3)
    merged_count = 0
    for base in range(90, 120):
        left = spans_from([
            {"startFrame": base, "endFrame": base + 3, "label": "waiting", "confidence": .9},
            {"startFrame": base + 4, "endFrame": base + 7, "label": "rework", "confidence": .9},
        ], lw, lw.frame_limit, LABELS)
        right = spans_from([
            {"startFrame": base - 75 + 4, "endFrame": base - 75 + 8, "label": "rework", "confidence": .95},
        ], rw, rw.frame_limit, LABELS)
        before_end = left[1].end
        merge_overlap(left, right, lw, rw)
        if left[1].end != before_end:
            merged_count += 1
    assert merged_count == 0
