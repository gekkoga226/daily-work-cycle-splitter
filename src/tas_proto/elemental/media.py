from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


MAX_INLINE_BYTES = 15 * 1024 * 1024


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key_for(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_text(path: Path, text: str) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(text.encode("utf-8"))
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def probe(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=duration,nb_frames:format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    info = json.loads(result.stdout)
    if not info.get("streams"):
        raise ValueError("No video stream in input")
    return info


def duration_of(path: Path) -> float:
    info = probe(path)
    duration = info["streams"][0].get("duration", "N/A")
    if duration == "N/A":
        duration = info["format"]["duration"]
    return float(duration)


@dataclass(frozen=True)
class Window:
    start: float
    end: float
    core_start: float
    core_end: float
    fps: float
    pass_index: int = 0
    crop: tuple[float, float, float, float] | None = None

    @property
    def frame_limit(self) -> int:
        return math.ceil(round((self.end - self.start) * self.fps, 8))


def scan_windows(duration: float, chunk: int, overlap: int, fps: int,
                 pass_index: int, offset: float) -> list[Window]:
    # Shift both the cut and the sampling phase during the second observation.
    first_cut = chunk // 2 if pass_index and chunk >= 2 else chunk
    cuts = [0, *range(first_cut, math.ceil(duration), chunk), duration]
    return [
        Window(max(0, start - overlap) + offset, min(duration, end + overlap),
               start, end, fps, pass_index)
        for start, end in zip(cuts, cuts[1:])
        if max(0, start - overlap) + offset < min(duration, end + overlap)
    ]


def render(video: Path, source_key: str, window: Window, cache: Path, *,
           bound_size: bool = False) -> tuple[Path, int]:
    cache.mkdir(parents=True, exist_ok=True)
    render_key = key_for(["video-v2", bound_size, source_key, asdict(window)])
    path = cache / f"{render_key}.mp4"
    if not path.is_file():
        # Round up at the source end to retain the last partial sampling period.
        eof_rounding = "up" if bound_size else "near"
        sampling = f"fps=fps={window.fps}:start_time=0:round={eof_rounding}:eof_action=pass"
        scale = ("scale=640:360:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                 "pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1")
        font = "fontfile='C\\:/Windows/Fonts/arial.ttf':" if os.name == "nt" else ""
        number = f"drawtext={font}text='frame %{{n}}':x=10:y=10:fontsize=28:fontcolor=white:box=1:boxcolor=black"
        if window.crop:
            x, y, width, height = window.crop
            filters = (f"[0:v:0]{sampling},split[wide][hands];[wide]{scale}[left];"
                       f"[hands]crop=iw*{width}:ih*{height}:iw*{x}:ih*{y},{scale}[right];"
                       f"[left][right]hstack,{number}[out]")
        else:
            filters = f"[0:v:0]{sampling},{scale},{number}[out]"

        bitrate = []
        if bound_size:
            # Reserve space for the muxer and VBV buffer. Keep the full time
            # range even on long, high-motion clips.
            rate = min(4_000_000, int(MAX_INLINE_BYTES * 6 * window.fps / window.frame_limit))
            bitrate = ["-maxrate", str(rate), "-bufsize", str(min(rate, 1_000_000))]

        with NamedTemporaryFile(dir=cache, suffix=".mp4", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-y", "-filter_complex_threads", "2",
                 "-threads", "2", "-ss", f"{window.start:.6f}",
                 "-t", f"{window.end - window.start:.6f}", "-i", str(video),
                 "-filter_complex", filters, "-map", "[out]", "-an",
                 "-frames:v", str(window.frame_limit), "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
                 "-crf", "23", *bitrate, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)],
                check=True,
            )
            count = int(probe(temporary)["streams"][0]["nb_frames"])
            if count < 1:
                raise ValueError("FFmpeg produced an empty observation")
            if bound_size and temporary.stat().st_size > MAX_INLINE_BYTES:
                raise ValueError("Rendered segment exceeds the inline limit; lower segment_max_s")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path, count
    return path, int(probe(path)["streams"][0]["nb_frames"])
