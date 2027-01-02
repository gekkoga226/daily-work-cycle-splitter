from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .config import Settings, validate_crop
from .media import Window, render


@dataclass(frozen=True)
class Span:
    start: float
    end: float
    label: str
    confidence: float = 1.0
    object: str = ""
    position: str = ""


@dataclass(frozen=True)
class Observation:
    window: Window
    model: str
    zoom: bool
    main: list[Span]
    hands: dict[str, list[Span]]
    crop: tuple[float, float, float, float] | None = None
    finish_reason: str = "STOP"


def includes_hands(settings: Settings) -> bool:
    return settings.mode != "segment" or settings.segment_include_hands


def request_for(window: Window, frame_count: int, labels: dict[str, str],
                settings: Settings, model: str) -> dict:
    zoom = window.crop is not None
    segment = settings.mode == "segment"
    include_hands = includes_hands(settings)
    hand_instruction = (
        "For left and right separately, give short visible hand actions in order using the person's own left/right; "
        "omit uncertain hand attribution. Describe the visible object and its location briefly when identifiable. "
        "Do not assume two indistinguishable objects are the same item. "
        if include_hands else
        "Output only main; do not include separate left or right hand micro-events. "
    )
    prompt = (
        f"Segment this silent video into elemental work. "
        f"Use the overlaid frame numbers, 0 through {frame_count - 1}, sampled at {window.fps} fps. "
        f"Every interval uses inclusive startFrame and exclusive endFrame. The final endFrame is {frame_count}. "
        "In main, give one primary action at a time in order. Combine consecutive frames of the same action. "
        "Prefer actual change to the workpiece and completed inspections over incidental movements. "
        "Preserve short actions, rework and A-B-A transitions. Use unknown when visibility or identity is "
        "insufficient. Only use waiting or walking when directly visible. Confidence is 0 to 1. "
        + hand_instruction
        + "The only allowed labels and their definitions follow.\n"
        + json.dumps(labels, ensure_ascii=False)
    )
    if zoom:
        prompt += ("\nBoth panels show the same frame and instant. The left panel is the full scene and "
                   "the right panel is a fixed hand-area enlargement. Use the full scene if the hands leave the crop.")
    elif not segment:
        prompt += ("\nIf identifiable, give a box surrounding the typical active hand area as optional "
                   "handBox = [x, y, width, height], normalized to the complete displayed frame.")

    span = {"startFrame": {"type": "INTEGER"}, "endFrame": {"type": "INTEGER"},
            "label": {"type": "STRING", "enum": list(labels)}, "confidence": {"type": "NUMBER"}}
    if include_hands:
        hand = {**span, "object": {"type": "STRING"}, "position": {"type": "STRING"}}
        properties = {name: {"type": "ARRAY", "items": {"type": "OBJECT", "properties": fields,
                       "required": list(span)}} for name, fields in (("main", span), ("left", hand), ("right", hand))}
        required = ["main", "left", "right"]
    else:
        properties = {"main": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": span,
                               "required": list(span)}}}
        required = ["main"]
    if not zoom and not segment:
        properties["handBox"] = {"type": "ARRAY", "items": {"type": "NUMBER"}, "minItems": 4, "maxItems": 4}
    thinking = settings.flash_zoom_thinking if zoom else settings.flash_coarse_thinking
    generation = {
        "candidateCount": 1,
        "maxOutputTokens": settings.zoom_output_tokens if zoom else settings.coarse_output_tokens,
        "responseMimeType": "application/json",
        "responseSchema": {"type": "OBJECT", "properties": properties, "required": required},
        "mediaResolution": f"MEDIA_RESOLUTION_{settings.zoom_resolution if zoom else settings.coarse_resolution}",
        "thinkingConfig": {"thinkingLevel": thinking if model == settings.flash_model else "MEDIUM"},
    }
    if segment:
        generation["maxOutputTokens"] = settings.segment_argon_output_tokens
        generation["thinkingConfig"]["thinkingLevel"] = settings.segment_argon_thinking
    # STATIC is the Vertex default. The clip has been sampled and contains no audio.
    return {"prompt": prompt, "video": {"videoMetadata": {"fps": window.fps}}, "generation": generation}


def spans_from(rows, window: Window, frames: int, labels: dict[str, str]) -> list[Span]:
    if not isinstance(rows, list):
        return []
    spans = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        start, end = row.get("startFrame"), row.get("endFrame")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= frames:
            continue
        start_s = round(window.start + start / window.fps, 6)
        end_s = round(min(window.end, window.start + end / window.fps), 6)
        label, confidence = row.get("label"), row.get("confidence")
        if not isinstance(label, str) or label not in labels:
            label = "unknown"
        if not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            confidence = 0.0
        if end_s > start_s:
            spans.append(Span(start_s, end_s, label, confidence, str(row.get("object", "")),
                              str(row.get("position", ""))))
    return sorted(spans, key=lambda span: (span.start, span.end))


def decode_reply(reply: dict) -> tuple[str, dict]:
    candidate = next(iter(reply.get("candidates", [])), {})
    reason = candidate.get("finishReason", "NO_CANDIDATE")
    if reason == "STOP":
        parts = candidate.get("content", {}).get("parts", [])
        try:
            decoded = json.loads("".join(part.get("text", "") for part in parts if not part.get("thought")))
            if isinstance(decoded, dict):
                return reason, decoded
        except (ValueError, TypeError):
            pass
        reason = "INVALID_JSON"
    return reason, {}


def observe(video: Path, source: str, window: Window, model: str, labels: dict[str, str],
            settings: Settings, cache: Path, gemini) -> Observation:
    clip, count = render(video, source, window, cache, bound_size=settings.mode == "segment")
    body = request_for(window, count, labels, settings, model)
    reason, result = decode_reply(gemini.call(model, body, clip, count))
    include_hands = includes_hands(settings)
    required = ("main", "left", "right") if include_hands else ("main",)
    if reason == "STOP" and not all(isinstance(result.get(name), list) for name in required):
        reason, result = "INVALID_JSON", {}
    crop = None
    if "handBox" in result:
        try:
            box = tuple(round(float(value), 4) for value in result["handBox"])
            validate_crop(box)
            crop = box
        except (TypeError, ValueError):
            pass
    hands = ({hand: spans_from(result.get(hand), window, count, labels) for hand in ("left", "right")}
             if include_hands else {"left": [], "right": []})
    return Observation(window, model, bool(window.crop), spans_from(result.get("main"), window, count, labels),
                       hands, crop, reason)
