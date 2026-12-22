"""Standalone RF-DETR keypoint ONNX inference; no torch dependency.

Decoder follows the RF-DETR 1.13.2 postprocess contract (Apache-2.0,
Copyright 2025 Roboflow). Validated only for the pinned preview export.
"""
import json
import cv2
import numpy as np
import onnxruntime as ort


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -88, 88)))


def logsumexp(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


class PoseORT:
    def __init__(self, path, providers=('CUDAExecutionProvider', 'CPUExecutionProvider')):
        ort.preload_dlls(directory='')
        if providers[0] not in ort.get_available_providers():
            raise RuntimeError('Requested provider unavailable')
        options = ort.SessionOptions()
        if providers[0] == 'CUDAExecutionProvider':
            options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
        requested = [providers[0]] if providers[0] == 'CUDAExecutionProvider' else list(providers)
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=requested)
        if self.session.get_providers()[0] != providers[0]:
            raise RuntimeError('Requested provider unavailable')
        self.session.disable_fallback()
        self.meta = json.loads(self.session.get_modelmeta().custom_metadata_map['rfdetr_inference'])
        m = self.meta
        if (m['schema_version'], m['task'], m['input_shape'], m['num_keypoints_per_class'], m['trace_alpha']) != (1, 'keypoints', [1,3,576,576], [0,17], 0.2):
            raise ValueError('Unsupported model metadata')
        self.input_name = m['input_name']
        expected = {'producer_version': '1.13.2', 'variant': 'rfdetr-keypoint-preview',
                    'input_name': 'input', 'input_layout': 'NCHW', 'input_dtype': 'float32',
                    'outputs': {'pred_boxes': 'dets', 'pred_logits': 'labels', 'pred_keypoints': 'keypoints'},
                    'means': [0.485, 0.456, 0.406], 'stds': [0.229, 0.224, 0.225],
                    'num_select': 100, 'channel_order': 'RGB', 'resize_interpolation': 'bilinear',
                    'resize_antialias': False}
        if any(m.get(k) != v for k, v in expected.items()):
            raise ValueError('Unsupported model metadata')
        inputs = [(x.name, x.shape, x.type) for x in self.session.get_inputs()]
        outputs = [(x.name, x.shape, x.type) for x in self.session.get_outputs()]
        if inputs != [('input', [1, 3, 576, 576], 'tensor(float)')] or outputs != [
            ('dets', [1, 100, 4], 'tensor(float)'), ('labels', [1, 100, 2], 'tensor(float)'),
            ('keypoints', [1, 100, 34, 8], 'tensor(float)')]:
            raise ValueError('Unsupported model input/output')

    def preprocess(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / np.float32(255)
        def fma(a, b, c):
            return (a.astype(np.float64) * np.asarray(b, dtype=np.float64) + np.asarray(c, dtype=np.float64)).astype(np.float32)
        def indices(length):
            scale = np.float32(length / 576)
            coord = np.maximum(np.float32(0), fma(np.full(576, scale), np.arange(576, dtype=np.float32) + np.float32(.5), np.float32(-.5)))
            lo = coord.astype(np.int32)
            return lo, np.minimum(lo + 1, length - 1), coord - lo.astype(np.float32)
        y0, y1, fy = indices(rgb.shape[0]); x0, x1, fx = indices(rgb.shape[1])
        fx = fx[None, :, None]; fy = fy[:, None, None]
        top = fma(1 - fx, rgb[y0[:, None], x0], fx * rgb[y0[:, None], x1])
        bottom = fma(1 - fx, rgb[y1[:, None], x0], fx * rgb[y1[:, None], x1])
        resized = fma(1 - fy, top, fy * bottom)
        x = (resized - np.asarray(self.meta['means'], dtype=np.float32)) / np.asarray(self.meta['stds'], dtype=np.float32)
        return np.ascontiguousarray(x.transpose(2,0,1)[None])

    def raw(self, bgr):
        names = self.meta['outputs']
        return self.session.run([names['pred_boxes'], names['pred_logits'], names['pred_keypoints']], {self.input_name:self.preprocess(bgr)})

    def decode(self, outputs, shape, threshold=0.5):
        boxes, logits, points = (v[0] for v in outputs)
        if boxes.shape != (100,4) or logits.shape != (100,2) or points.shape != (100,34,8):
            raise ValueError('Unexpected output shape')
        probs = sigmoid(logits).reshape(-1)
        ix = np.argsort(-probs, kind='stable')[:self.meta['num_select']]
        q, cls = ix // 2, ix % 2
        score = probs[ix].copy()
        k = points[q,17:34,:]
        mask = cls == 1
        active = k[mask]
        if len(active):
            a, b, c = active[...,4], active[...,5], active[...,6]
            t1, t2 = -2*a, -2*c
            t3 = 2*np.log(np.maximum(np.abs(b),1e-12)) + t1 + t2
            trace = logsumexp(np.stack((t1,t2,t3),axis=-1))
            logw = np.log(np.maximum(sigmoid(active[...,2]),1e-12))
            lm = logsumexp(trace+logw) - logsumexp(logw)
            score[mask] = np.minimum(sigmoid(np.log(score[mask]) - np.float32(.2)*lm), np.nextafter(np.float32(1), np.float32(0)))
        keep = mask & (score > threshold)
        q, score, k = q[keep], score[keep], k[keep]
        h,w = shape[:2]
        b = boxes[q]; cx,cy,bw,bh = b.T
        scale = np.array([w,h,w,h], dtype=np.float32)
        xyxy = np.clip(np.stack((cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2),axis=1)*scale,0,scale)
        xy = k[...,:2] * np.array([w,h],dtype=np.float32)
        return {'boxes':xyxy, 'xy':xy, 'keypoint_confidence':sigmoid(k[...,2]), 'detection_confidence':score, 'query':q}

    def predict(self, bgr, threshold=0.5):
        return self.decode(self.raw(bgr), bgr.shape, threshold)
