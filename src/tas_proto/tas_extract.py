import argparse
import hashlib
import json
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


class RFModels:
    def __init__(self, directory):
        from .rfdetr_pose import PoseORT
        path = directory / 'rfdetr-keypoint-preview.onnx'
        expected = 'cd5f7ddd59553d28ae9828e48588a466a413694df6df94ad00e9b831ac301433'
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        if digest != expected:
            raise ValueError('RF-DETR ONNX SHA256 mismatch')
        self.model = PoseORT(path)
        self.sha256 = digest

    def detect_all(self, frame):
        result = self.model.predict(frame, threshold=0.1)
        boxes, scores = result['boxes'], result['detection_confidence']
        xy, conf = result['xy'], result['keypoint_confidence']
        if xy.shape != (len(boxes), 17, 2) or conf.shape != (len(boxes), 17):
            raise ValueError('Invalid RF-DETR keypoints')
        if not all(np.isfinite(a).all() for a in (boxes, scores, xy, conf)):
            raise ValueError('Non-finite RF-DETR output')
        valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        self.queries = result['query'][valid]
        return boxes[valid], scores[valid], xy[valid], conf[valid]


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
    if isinstance(models, RFModels):
        boxes, scores, all_xy, all_conf = models.detect_all(frame)
    else:
        boxes, scores = models.detect(frame)
    points = {}
    for step, _ in steps:
        sec = step / fps
        if isinstance(models, RFModels):
            ids = tracker.update(boxes, scores, sec, xy=all_xy, conf=all_conf,
                                 queries=models.queries, duplicate_mode=getattr(tracker, 'duplicate_mode', 'none'),
                                 decision_log=getattr(tracker, 'decision_log', None))
        else:
            ids = tracker.update(boxes, scores, sec)
        missing = [i for i in ids if i not in points]
        if missing:
            if isinstance(models, RFModels):
                xy, conf = all_xy[missing], all_conf[missing]
            else:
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


def extract(timeline_path, output, fps, models_dir, pose_model='body7', duplicate_mode='none', decision_log=None):
    doc = read_json(timeline_path)
    schemas.timeline(doc)
    inputs = [timeline_path, *(timeline_path.parent / s["path"] for s in doc["segments"])]
    if output.resolve() in {p.resolve() for p in inputs}:
        raise ValueError("Output would overwrite an input")
    if fps is None:
        fps = doc["fps"]
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    models = RFModels(models_dir) if pose_model == 'rfdetr' else Models(models_dir)
    tracker = Tracker(max_lost_sec=max(2., 2/fps))
    if pose_model != 'rfdetr' and (duplicate_mode != 'none' or decision_log is not None):
        raise ValueError('Duplicate validation is only available for RF-DETR')
    tracker.duplicate_mode = duplicate_mode
    tracker.decision_log = decision_log
    gaps = {g["before_file_idx"] for g in doc["recording_gap"]}
    buffer = []
    sampled = rows = 0
    spans = [(s["start_sec"], s["start_sec"] + s["duration_sec"]) for s in doc["segments"]]
    schema = schemas.indexed_tracks(fps, spans)
    metadata = dict(schema.metadata or {})
    record = {'pose_model': pose_model, 'tracker_high': 0.5, 'tracker_low': 0.1}
    if pose_model == 'rfdetr':
        record.update(onnx_sha256=models.sha256, decoder_version='rfdetr-1.13.2-numpy-v1',
                      detection_threshold=0.1, duplicate_mode=duplicate_mode)
    metadata[b'tas.extract'] = json.dumps(record).encode()
    schema = schema.with_metadata(metadata)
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
    parser.add_argument('--pose-model', choices=('body7', 'rfdetr'), default='body7')
    parser.add_argument('--duplicate-mode', choices=('none', 'containment', 'skeleton'), default='none')
    parser.add_argument('--decision-log', type=Path, help='Write RF-DETR new-ID decisions as JSON lines')
    parser.add_argument("--output", type=Path, default=Path("tracks_pose.parquet"))
    args = parser.parse_args()
    if args.decision_log is not None:
        if args.duplicate_mode == 'none' or args.pose_model != 'rfdetr':
            parser.error('--decision-log requires RF-DETR and a duplicate mode')
        doc = read_json(args.timeline)
        protected = [args.timeline, args.output, args.models_dir / 'rfdetr-keypoint-preview.onnx']
        protected.extend(args.timeline.parent / s['path'] for s in doc['segments'])
        if args.decision_log.resolve() in {p.resolve() for p in protected}:
            parser.error('--decision-log must not overwrite an input or the output')
    if args.decision_log is None and args.duplicate_mode == 'none':
        extract(args.timeline, args.output, args.fps, args.models_dir, args.pose_model)
    else:
        if args.decision_log is None:
            extract(args.timeline, args.output, args.fps, args.models_dir, args.pose_model, args.duplicate_mode)
        else:
            with args.decision_log.open('w', encoding='utf8') as stream:
                extract(args.timeline, args.output, args.fps, args.models_dir, args.pose_model, args.duplicate_mode,
                        lambda row: stream.write(json.dumps(row) + '\n'))
