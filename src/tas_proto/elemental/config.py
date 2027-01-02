from __future__ import annotations

import json
import math
import os
import re
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path


REQUIRED_LABELS = {"unknown", "waiting", "walking", "rework"}


@dataclass(frozen=True)
class Settings:
    project: str = ""
    location: str = "global"
    auth: str = "adc"
    flash_model: str = "gemini-3.8-flash"
    argon_model: str = "gemini-4-argon"
    tier: str = "standard"
    fps: int = 2
    second_observation: bool = True
    second_offset_s: float = 0.25
    chunk_s: int = 120
    overlap_s: int = 12
    coarse_resolution: str = "HIGH"
    zoom_resolution: str = "HIGH"
    coarse_output_tokens: int = 16384
    zoom_output_tokens: int = 8192
    flash_coarse_thinking: str = "LOW"
    flash_zoom_thinking: str = "HIGH"
    workers: int = 1
    argon_fraction: float = 0.2
    cheap_zoom_fraction: float = 0.3
    audit_fraction: float = 0.08
    min_confidence: float = 0.7
    hand_crop: tuple[float, float, float, float] = (0.2, 0.35, 0.6, 0.65)
    budget_jpy: float = 1000
    jpy_per_usd: float = 165
    budget_usd: float = 6.5
    pricing_file: str = ""
    mode: str = "tiered"
    segment_flash_fps: float = 0.125
    segment_argon_fps: float = 1.0
    segment_overlap_s: float = 30.0
    segment_max_s: int = 1800
    segment_flash_output_tokens: int = 2048
    segment_argon_output_tokens: int = 16384
    segment_argon_thinking: str = "MEDIUM"
    segment_include_hands: bool = True

    def validate(self) -> None:
        if not isinstance(self.second_observation, bool) or not isinstance(self.segment_include_hands, bool):
            raise ValueError("Boolean settings must be true or false")
        if self.mode not in {"tiered", "segment"}:
            raise ValueError("Use mode tiered or segment")
        if self.mode == "segment":
            if self.location != "global":
                raise ValueError("Segment mode uses Argon and requires Vertex AI global")
            if not all(0.01 <= fps <= 24 for fps in (self.segment_flash_fps, self.segment_argon_fps)):
                raise ValueError("Segment frame rates must be between 0.01 and 24")
            if not (type(self.segment_max_s) is int and 1 <= self.segment_max_s <= 1800
                    and 0 <= self.segment_overlap_s < self.segment_max_s / 2):
                raise ValueError("Use a segment_max_s of 1–1800 and segment_overlap_s below half the maximum")
            if not (type(self.segment_flash_output_tokens) is int
                    and 1 <= self.segment_flash_output_tokens <= 65536):
                raise ValueError("segment_flash_output_tokens must be between 1 and 65536")
            if not (type(self.segment_argon_output_tokens) is int
                    and 1 <= self.segment_argon_output_tokens <= 32768):
                raise ValueError("segment_argon_output_tokens must be between 1 and 32768")
            if self.segment_argon_thinking not in {"LOW", "MEDIUM", "HIGH"}:
                raise ValueError("Use LOW, MEDIUM or HIGH for segment_argon_thinking")
        if self.tier not in {"cheap", "standard", "full"} or self.fps not in {2, 4}:
            raise ValueError("Use tier cheap, standard or full and fps 2 or 4")
        if self.second_offset_s not in {0.125, 0.25}:
            raise ValueError("second_offset_s must be 0.125 or 0.25")
        if not 1 <= self.chunk_s <= 180 or not 0 <= self.overlap_s < self.chunk_s / 2:
            raise ValueError("Use chunk_s of 1–180 and overlap_s below half the chunk")
        if self.auth not in {"adc", "adc-file"}:
            raise ValueError("Use adc or adc-file for Vertex AI credentials")
        if not re.fullmatch(r"[a-z0-9-]+", self.location):
            raise ValueError("Invalid Vertex location")
        if self.tier == "full" and self.location != "global":
            raise ValueError("Full uses Argon and requires Vertex AI global")
        if (self.tier == "standard" and self.argon_fraction > 0 and self.location != "global"):
            raise ValueError("Set argon_fraction to 0 to run standard in a regional endpoint")
        if (not self.flash_model.startswith("gemini-3.8-flash")
                or "lite" in self.flash_model.lower() or "cyber" in self.flash_model.lower()
                or not self.argon_model.startswith("gemini-4-argon")
                or "cyber" in self.argon_model.lower()):
            raise ValueError("Use Gemini 3.8 Flash and Gemini 4 Argon model IDs")
        for field in ("project", "flash_model", "argon_model"):
            value = getattr(self, field)
            if value and not re.fullmatch(r"[a-zA-Z0-9._-]+", value):
                raise ValueError(f"Invalid {field}")
        for value in (self.coarse_resolution, self.zoom_resolution):
            if value not in {"LOW", "MEDIUM", "HIGH"}:
                raise ValueError("Use LOW, MEDIUM or HIGH media resolution")
        coarse_limit = 32768 if self.tier == "full" else 65536
        zoom_limit = 32768 if self.tier in {"standard", "full"} and self.argon_fraction > 0 else 65536
        if not (type(self.coarse_output_tokens) is int and 1 <= self.coarse_output_tokens <= coarse_limit):
            raise ValueError(f"coarse_output_tokens must be between 1 and {coarse_limit}")
        if not (type(self.zoom_output_tokens) is int and 1 <= self.zoom_output_tokens <= zoom_limit):
            raise ValueError(f"zoom_output_tokens must be between 1 and {zoom_limit}")
        for value in (self.flash_coarse_thinking, self.flash_zoom_thinking):
            if value not in {"LOW", "MEDIUM", "HIGH"}:
                raise ValueError("Use LOW, MEDIUM or HIGH Flash thinking")
        if not 1 <= self.workers <= 8:
            raise ValueError("workers must be between 1 and 8")
        for value in (self.argon_fraction, self.audit_fraction,
                      self.min_confidence, self.cheap_zoom_fraction):
            if not 0 <= value <= 1:
                raise ValueError("Fractions and confidence must be between 0 and 1")
        for value in (self.budget_jpy, self.jpy_per_usd, self.budget_usd):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Budget and exchange rate must be finite and positive")
        validate_crop(self.hand_crop)


def validate_crop(crop):
    if not isinstance(crop, (list, tuple)) or len(crop) != 4:
        raise ValueError("Crop requires x, y, width, height as fractions")
    x, y, width, height = crop
    if not (0 <= x < 1 and 0 <= y < 1 and width >= .05 and height >= .05
            and x + width <= 1.000001 and y + height <= 1.000001):
        raise ValueError("Crop must fit within the frame and span at least 5% of each side")


def load_settings(path: Path | None, tier: str | None, mode: str | None = None,
                  overrides: dict | None = None) -> Settings:
    values = tomllib.loads(path.read_text(encoding="utf-8")) if path else {}
    defaults = Settings()
    for field in fields(defaults):
        name = f"TAS_{field.name.upper()}"
        if name not in os.environ:
            continue
        default = getattr(defaults, field.name)
        raw = os.environ[name]
        if isinstance(default, bool):
            if raw.lower() not in {"true", "false", "1", "0"}:
                raise ValueError(f"{name} must be true or false")
            values[field.name] = raw.lower() in {"true", "1"}
        elif isinstance(default, tuple):
            values[field.name] = tuple(map(float, raw.split(",")))
        else:
            values[field.name] = type(default)(raw)
    if tier:
        values["tier"] = tier
    if mode:
        values["mode"] = mode
    if overrides:
        values.update({key: value for key, value in overrides.items() if value is not None})
    settings = replace(defaults, **values)
    settings.validate()
    return settings


def read_labels(path: Path) -> dict[str, str]:
    labels = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(labels, dict) or not REQUIRED_LABELS <= labels.keys():
        raise ValueError("Label master must include unknown, waiting, walking and rework")
    if not all(isinstance(text, str) and text.strip() and name.strip()
               for name, text in labels.items()):
        raise ValueError("Every label needs a name and description")
    return labels
