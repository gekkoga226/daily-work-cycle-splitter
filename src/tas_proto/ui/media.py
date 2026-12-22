"""Range-request video streaming and PTS-based frame JPEG extraction."""
from bisect import bisect_left
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
import threading

import av
import cv2
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

CHUNK_SIZE = 256 * 1024
FRAME_CACHE_LIMIT = 128


class _FrameCache:
    def __init__(self, limit=FRAME_CACHE_LIMIT):
        self._limit = limit
        self._data = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                self._data.move_to_end(key)
            return val

    def set(self, key, val):
        with self._lock:
            self._data[key] = val
            self._data.move_to_end(key)
            while len(self._data) > self._limit:
                self._data.popitem(last=False)


_CACHE = _FrameCache()


def _parse_range_header(range_header, file_size):
    """Parse HTTP Range header like 'bytes=0-1023' or 'bytes=500-'."""
    if not range_header or not range_header.startswith("bytes="):
        return None
    spec = range_header[6:].split(",")[0].strip()
    if "-" not in spec:
        raise HTTPException(status_code=416, detail="Invalid Range header")
    start_str, end_str = spec.split("-", 1)
    if start_str == "":
        suffix_len = int(end_str)
        if suffix_len <= 0:
            raise HTTPException(status_code=416, detail="Invalid suffix range")
        start = max(0, file_size - suffix_len)
        end = file_size - 1
    else:
        start = int(start_str)
        end = int(end_str) if end_str else file_size - 1
    if start < 0 or start >= file_size or end < start:
        raise HTTPException(
            status_code=416,
            detail="Requested range not satisfiable",
            headers={"Content-Range": f"bytes */{file_size}"},
        )
    end = min(end, file_size - 1)
    return start, end


def stream_video_response(path, request: Request):
    """Return a 200 or 206 Partial Content response supporting seekable HTML5 <video>."""
    path = Path(path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="動画ファイルが見つかりません")
    file_size = path.stat().st_size
    if file_size == 0:
        raise HTTPException(status_code=404, detail="動画ファイルが空です")

    byte_range = _parse_range_header(request.headers.get("range"), file_size)
    if byte_range is None:
        start, end = 0, file_size - 1
        status_code = 200
    else:
        start, end = byte_range
        status_code = 206

    length = end - start + 1

    def iterator():
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(CHUNK_SIZE, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(length),
        "Cache-Control": "no-store",
    }
    if status_code == 206:
        headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"

    return StreamingResponse(iterator(), status_code=status_code, media_type="video/mp4", headers=headers)


def locate_timeline_sec(timeline_doc, sec):
    """Map unified timeline seconds to (segment_index, segment, local_sec)."""
    segments = timeline_doc["segments"]
    sec = max(0.0, min(float(sec), float(timeline_doc["duration_sec"])))
    for idx, seg in enumerate(segments):
        seg_start = float(seg["start_sec"])
        seg_end = seg_start + float(seg["duration_sec"])
        if sec <= seg_end or idx == len(segments) - 1:
            local = max(0.0, min(sec - seg_start, float(seg["duration_sec"])))
            return idx, seg, local
    last = segments[-1]
    return len(segments) - 1, last, float(last["duration_sec"])


def extract_frame_jpeg(project_dir, timeline_doc, sec, *, width=480):
    """Decode nearest frame to `sec` using timeline PTS and return JPEG bytes."""
    pdir = Path(project_dir)
    idx, seg, local = locate_timeline_sec(timeline_doc, sec)
    video_path = (pdir / seg["path"]).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file missing: {video_path}")

    pts_list = seg["pts"]
    tick = Fraction(seg["time_base"])
    target_pts = pts_list[0] + Fraction(str(round(local, 4))) / tick
    pos = bisect_left(pts_list, target_pts)
    if pos == len(pts_list) or (pos > 0 and target_pts - pts_list[pos - 1] <= pts_list[pos] - target_pts):
        pos -= 1
    chosen_pts = pts_list[pos]

    mtime = video_path.stat().st_mtime_ns
    cache_key = (str(video_path), mtime, chosen_pts, int(width))
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return cached

    target_time = chosen_pts * tick
    bgr = None
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        seek_ts = int(target_time / stream.time_base)
        container.seek(max(0, seek_ts), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            frame_time = frame.pts * frame.time_base
            bgr = frame.to_ndarray(format="bgr24")
            if frame_time >= target_time:
                break

    if bgr is None:
        raise ValueError("フレームのデコードに失敗しました")

    if width and width > 0 and bgr.shape[1] > width:
        scale = width / bgr.shape[1]
        new_h = max(1, int(round(bgr.shape[0] * scale)))
        bgr = cv2.resize(bgr, (int(width), new_h), interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    if not ok:
        raise ValueError("JPEGエンコードに失敗しました")
    data = encoded.tobytes()
    _CACHE.set(cache_key, data)
    return data
