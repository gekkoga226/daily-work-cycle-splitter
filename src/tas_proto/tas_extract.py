import argparse
import math
from itertools import groupby
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import schemas
from .files import read_json, staged
from .tas_ingest import sample_grid
from .tracking import Tracker


class Models:
    def __init__(self, directory):
        import onnxruntime as ort
        ort.preload_dlls(directory="")
        from rtmlib import RTMPose, YOLOX
        det = directory / "yolox_m_coco.onnx"
        pose = directory / "rtmpose_m_body7_256x192.onnx"
        if not det.is_file() or not pose.is_file():
            raise FileNotFoundError(f"Missing ONNX weights in {directory}")
        self.det = YOLOX(str(det), det_mode="multiclass", device="cuda")
        self.pose = RTMPose(str(pose), model_input_size=(192, 256), device="cuda")
        for model in (self.det, self.pose):
            if model.session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDAExecutionProvider required for both models")
            model.session.disable_fallback()
        grids, strides = [], []
        for stride in (8, 16, 32):
            ny, nx = (size // stride for size in self.det.model_input_size)
            y, x = np.indices((ny, nx))
            grids.append(np.column_stack((x.ravel(), y.ravel())))
            strides.extend([stride] * (nx*ny))
        self.grid = np.concatenate(grids)
        self.stride = np.asarray(strides)[:, None]

    def detect(self, frame):
        from rtmlib.tools.object_detection.post_processings import multiclass_nms
        image, ratio = self.det.preprocess(frame)
        pred = self.det.inference(image)[0][0]
        center = (pred[:, :2] + self.grid) * self.stride
        half = np.exp(pred[:, 2:4]) * self.stride / 2
        boxes = np.column_stack((center-half, center+half)) / ratio
        person_scores = pred[:, 4:5] * pred[:, 5:6]
        dets, _ = multiclass_nms(boxes, person_scores, self.det.nms_thr, 0.1)
        if dets is None:
            return np.empty((0, 4)), np.empty(0)
        h, w = frame.shape[:2]
        boxes = np.clip(dets[:, :4], 0, [w, h, w, h])
        valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        return boxes[valid], dets[valid, 4]


def frames(path, segment, samples):
    """Verify decoded PTS and convert only sampled frames to BGR."""
    tick = Fraction(segment["time_base"])
    pts = segment["pts"]
    groups = groupby(samples, key=lambda pair: pair[1])
    target, steps = next(groups, (None, None))
    with av.open(str(path)) as container:
        count = 0
        for idx, frame in enumerate(container.decode(video=0)):
            count += 1
            if (idx >= len(pts) or frame.pts is None or frame.pts * frame.time_base != pts[idx] * tick
                    or (frame.width, frame.height) != (segment["width"], segment["height"])):
                raise ValueError(f"Decode disagrees with timeline: {path}, frame {idx}")
            if idx == target:
                yield idx, list(steps), frame.to_ndarray(format="bgr24")
                target, steps = next(groups, (None, None))
        if count != len(pts):
            raise ValueError(f"Short decode: {path}")


def frame_rows(models, tracker, frame, steps, idx, part, s, fps):
    box_scale = [s["width"], s["height"]] * 2
    boxes, scores = models.detect(frame)
    points = {}
    for step, _ in steps:
        sec = step / fps
        ids = tracker.update(boxes, scores, sec)
        missing = [i for i in ids if i not in points]
        if missing:
            xy, conf = models.pose(frame, boxes[missing])
            norm = np.clip(xy / [s["width"], s["height"]], 0, 1)
            kp = np.dstack((norm, np.clip(conf, 0, 1)))
            if kp.shape != (len(missing), 17, 3) or not np.isfinite(kp).all():
                raise ValueError("Invalid RTMPose output")
            points.update(zip(missing, kp.tolist()))
        for i, ident in ids.items():
            box = boxes[i] / box_scale
            yield dict(timeline_sec=sec, source_file_idx=part, frame_idx=idx,
                       track_id=ident, bbox_xyxy=box.tolist(), det_score=scores[i],
                       keypoints=points[i])


def extract(timeline_path, output, fps, models_dir):
    doc = read_json(timeline_path)
    schemas.timeline(doc)
    inputs = [timeline_path, *(timeline_path.parent / s["path"] for s in doc["segments"])]
    if output.resolve() in {p.resolve() for p in inputs}:
        raise ValueError("Output would overwrite an input")
    if fps is None:
        fps = doc["fps"]
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    models = Models(models_dir)
    tracker = Tracker(max_lost_sec=max(2., 2/fps))
    gaps = {g["before_file_idx"] for g in doc["recording_gap"]}
    buffer = []
    sampled = rows = 0
    spans = [(s["start_sec"], s["start_sec"] + s["duration_sec"]) for s in doc["segments"]]
    schema = schemas.indexed_tracks(fps, spans)
    with staged(output) as temp, pq.ParquetWriter(temp, schema, **schemas.PARQUET_OPTIONS) as writer:
        for part, s in enumerate(doc["segments"]):
            if part in gaps:
                tracker.tracks.clear()
            samples = s["samples"] if fps == doc["fps"] else sample_grid(s, fps)
            source = timeline_path.parent / s["path"]
            for idx, steps, frame in frames(source, s, samples):
                sampled += len(steps)
                for row in frame_rows(models, tracker, frame, steps, idx, part, s, fps):
                    buffer.append(row)
                    rows += 1
                    if len(buffer) >= 4096:
                        writer.write_table(pa.Table.from_pylist(buffer, schema=schemas.TRACKS))
                        buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schemas.TRACKS))
    print(f"{sampled} sampled frames, {rows} person rows, {output.stat().st_size} bytes")


def main():
    parser = argparse.ArgumentParser(description="Extract normalized COCO-17 tracks on CUDA")
    parser.add_argument("timeline", type=Path)
    parser.add_argument("--fps", type=float, help="Override the indexed fps (ingest default 2)")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("tracks_pose.parquet"))
    args = parser.parse_args()
    extract(args.timeline, args.output, args.fps, args.models_dir)
