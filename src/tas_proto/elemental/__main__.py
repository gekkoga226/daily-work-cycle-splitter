from __future__ import annotations

import argparse
import csv
import io
import logging
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .config import Settings, load_settings, read_labels
from .gemini import (BudgetedGemini, BudgetStop, call_reservation_nanos, read_prices,
                     summarize_send_order, token_charge)
from .media import digest, duration_of, scan_windows, write_json, write_text
from .observe import observe
from .segment import (argon_windows, coarse_windows, integrate_segment, propose_split, reconcile,
                      segment_anomalies, segment_plan)
from .timeline import argon_checks, extract_candidates, integrate, plan_checks, zoom_window


LOG = logging.getLogger(__name__)


def scans(settings, duration):
    for window in scan_windows(duration, settings.chunk_s, settings.overlap_s, settings.fps, 0, 0):
        yield settings.flash_model, window
    if settings.tier == "full" or (settings.tier == "standard" and settings.second_observation):
        model = settings.argon_model if settings.tier == "full" else settings.flash_model
        offset = settings.second_offset_s if settings.second_observation else 0
        for window in scan_windows(duration, settings.chunk_s, settings.overlap_s, settings.fps, 1, offset):
            yield model, window


def plan(settings, duration, labels=None):
    if settings.mode == "segment":
        return segment_plan(settings, duration, labels or {})
    rates = read_prices(settings, standard_floor=True)
    sample = list(scans(settings, duration))

    def step(stage, model, frames, resolution, output):
        per_frame = 285 if resolution == "HIGH" else 75
        est_nanos = token_charge(frames * per_frame + 2500, output, rates[model])
        reserve_nanos = call_reservation_nanos(model, output, rates[model])
        return stage, model, output, est_nanos, reserve_nanos

    steps = [step("coarse", model, window.frame_limit, settings.coarse_resolution, settings.coarse_output_tokens)
             for model, window in sample]
    candidates = math.ceil(duration / 60 * 2.6)
    flash = candidates if settings.tier != "cheap" else math.ceil(candidates * settings.cheap_zoom_fraction)
    audits = math.ceil(duration / 10 * settings.audit_fraction)
    argon = math.ceil(candidates * settings.argon_fraction) if settings.tier != "cheap" else 0
    if flash + audits:
        flash_zoom = step("flash_checks", settings.flash_model, 100, settings.zoom_resolution,
                          settings.zoom_output_tokens)
        steps.extend([flash_zoom] * (flash + audits))
    if argon:
        argon_zoom = step("argon_checks", settings.argon_model, 100, settings.zoom_resolution,
                          settings.zoom_output_tokens)
        steps.extend([argon_zoom] * argon)
    return {
        "mode": "tiered",
        "tier": settings.tier,
        "duration_s": duration,
        "coarse_calls": len(sample),
        "assumed_candidates_per_minute": 2.6,
        "assumed_flash_zoom_calls": flash + audits,
        "assumed_argon_zoom_calls": argon,
        "output_token_limits": {
            "coarse": settings.coarse_output_tokens,
            "zoom": settings.zoom_output_tokens,
        },
        **summarize_send_order(steps, settings),
    }


def write_csv(path, rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text(path, stream.getvalue())


def run(video: Path, labels: dict[str, str], output: Path, cache: Path, settings: Settings,
        duration: float, gemini=None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    segment = settings.mode == "segment"
    mode_info = {"mode": "segment"} if segment else {"tier": settings.tier}
    manifest = {"status": "running", **mode_info, "duration_s": duration}
    coarse, flashes, argon = [], [], []
    try:
        cache.mkdir(parents=True, exist_ok=True)
        source = digest(video)
        manifest["input_sha256"] = source
        write_json(output / "run.json", manifest)
        if gemini is None:
            gemini = BudgetedGemini(cache / "requests.sqlite3", settings)

        def read_observation(job):
            model, window = job
            return observe(video, source, window, model, labels, settings, cache / "clips", gemini)

        def read_stage(stage, jobs, observations, read=read_observation):
            # Keep at most one wave in flight so a stopped request cannot spawn
            # another wave. Commit results in input order for reproducibility.
            with ThreadPoolExecutor(max_workers=settings.workers) as executor:
                for start in range(0, len(jobs), settings.workers):
                    for result in executor.map(read, jobs[start:start + settings.workers]):
                        observations.append(result)
                        write_json(output / f"{stage}.json", [asdict(item) for item in observations])
                        if result.finish_reason != "STOP":
                            LOG.warning("%s %.3f-%.3f: %s", stage, result.window.start,
                                        result.window.end, result.finish_reason)

        if segment:
            def read_split(window):
                return propose_split(video, source, window, settings, cache / "clips", gemini)

            splits = []
            read_stage("flash_splits", coarse_windows(settings, duration), splits, read_split)
            windows = [(settings.argon_model, window) for window in argon_windows(splits, duration, settings)]
            write_json(output / "chunks.json", [{"model": model, **asdict(window)} for model, window in windows])
            read_stage("argon_segments", windows, argon)
            anomalies = segment_anomalies(splits, argon, settings)
            combined = reconcile(argon, settings.min_confidence)
            manifest.update(flash_split_windows=len(splits), argon_segments=len(argon),
                            segment_include_hands=settings.segment_include_hands,
                            incomplete_responses=sum(item.finish_reason not in {"STOP", "NO_ELIGIBLE_FRAME"}
                                                     for item in splits + argon))
        else:
            windows = list(scans(settings, duration))
            write_json(output / "chunks.json", [{"model": model, **asdict(window)} for model, window in windows])
            read_stage("coarse", windows, coarse)
            rough = integrate(coarse, duration, settings.min_confidence)
            candidates = extract_candidates(coarse, rough, settings)
            checks, zooms = [], []
            for check in plan_checks(candidates, duration, settings):
                window = zoom_window(check, duration, coarse, settings)
                if window is not None:
                    checks.append(check)
                    zooms.append(window)
            write_json(output / "candidates.json", [asdict(item) for item in candidates])
            write_json(output / "checks.json", [asdict(item) for item in checks])
            read_stage("flash_checks", [(settings.flash_model, window) for window in zooms], flashes)
            selected = argon_checks(checks, flashes, settings) if settings.tier != "cheap" else set()
            write_json(output / "argon_selection.json", sorted(selected))
            read_stage("argon_checks", [(settings.argon_model, zooms[index]) for index in sorted(selected)], argon)
            combined = coarse + flashes + argon
            audits = [{"start_s": check.start, "end_s": check.end, "finish_reason": flash.finish_reason,
                       "new_transition_times_s": [b.start for a, b in zip(flash.main, flash.main[1:])
                                                  if a.label != b.label and "unknown" not in (a.label, b.label)
                                                  and min(a.confidence, b.confidence) >= settings.min_confidence
                                                  and abs(a.end - b.start) <= 1 / flash.window.fps]}
                      for check, flash in zip(checks, flashes) if check.audit]
            write_json(output / "audit.json", audits)
            manifest.update(coarse_calls=len(coarse), flash_checks=len(flashes), argon_checks=len(argon),
                            audit_checks=len(audits),
                            incomplete_responses=sum(item.finish_reason != "STOP" for item in combined))

        if segment:
            main, merge_anomalies = integrate_segment(combined, duration, settings)
            anomalies.extend(merge_anomalies)
            micro = []
            if settings.segment_include_hands:
                for hand in ("left", "right"):
                    hand_rows, hand_anomalies = integrate_segment(combined, duration, settings, hand)
                    micro.extend(hand_rows)
                    anomalies.extend(hand_anomalies)
            write_json(output / "segment_anomalies.json", anomalies)
            manifest["anomalies"] = len(anomalies)
        else:
            main = integrate(combined, duration, settings.min_confidence, argon_model=settings.argon_model)
            micro = [row for hand in ("left", "right")
                     for row in integrate(combined, duration, settings.min_confidence, hand,
                                          argon_model=settings.argon_model)]
        micro.sort(key=lambda row: (row["start_s"], row["hand"]))
        write_json(output / "timeline.json", {"duration_s": duration, "main": main, "micro_events": micro})
        time_fields = ["start_s", "end_s", "label", "needs_review"]
        write_csv(output / "timeline.csv", main, time_fields)
        write_csv(output / "micro_events.csv", micro, time_fields + ["hand", "object", "position"])
        manifest.update(status="completed")
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status="stopped", reason=str(error) or type(error).__name__)
        raise
    finally:
        write_json(output / "run.json", manifest)


def main() -> int:
    parser = argparse.ArgumentParser(description="Segment a video with Gemini on Vertex AI")
    parser.add_argument("video", type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/elemental-cache"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--tier", choices=("cheap", "standard", "full"))
    parser.add_argument("--mode", choices=("tiered", "segment"))
    parser.add_argument("--segment-include-hands", action=argparse.BooleanOptionalAction, default=None,
                        help="Include or omit left/right hand micro-events in segment mode")
    parser.add_argument("--coarse-output-tokens", type=int, default=None)
    parser.add_argument("--zoom-output-tokens", type=int, default=None)
    parser.add_argument("--segment-flash-output-tokens", type=int, default=None)
    parser.add_argument("--segment-argon-output-tokens", type=int, default=None)
    parser.add_argument("--limit-seconds", type=float)
    parser.add_argument("--plan", action="store_true", help="Estimate costs locally without sending video")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        overrides = {
            key: getattr(args, key)
            for key in ("segment_include_hands", "coarse_output_tokens", "zoom_output_tokens",
                        "segment_flash_output_tokens", "segment_argon_output_tokens")
            if getattr(args, key) is not None
        }
        settings = load_settings(args.config, args.tier, args.mode, overrides)
        labels = read_labels(args.labels)
        duration = duration_of(args.video)
        if args.limit_seconds is not None:
            if not math.isfinite(args.limit_seconds) or args.limit_seconds <= 0:
                raise ValueError("--limit-seconds must be finite and positive")
            duration = min(duration, args.limit_seconds)
        duration = round(duration, 6)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Input must have a positive, finite video duration")
        if args.plan:
            args.output.mkdir(parents=True, exist_ok=True)
            write_json(args.output / "plan.json", plan(settings, duration, labels))
        else:
            run(args.video, labels, args.output, args.cache_dir, settings, duration)
        return 0
    except BudgetStop as error:
        LOG.error("%s", error)
        return 2
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError) as error:
        LOG.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
