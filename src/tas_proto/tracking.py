"""ByteTrack-style two-pass association. State uses centre, size and velocities."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def measurement(box):
    return np.r_[(box[:2] + box[2:]) / 2, box[2:] - box[:2]]


class Track:
    def __init__(self, ident, box, sec):
        self.ident = ident
        self.state = np.r_[measurement(box), np.zeros(4)]
        self.cov = np.diag([4.] * 4 + [100.] * 4)
        self.last_seen = self.predicted_at = sec
        self.visible = True

    def predict(self, sec):
        dt = sec - self.predicted_at
        transform = np.eye(8)
        transform[:4, 4:] = np.eye(4) * dt
        self.state = transform @ self.state
        self.cov = transform @ self.cov @ transform.T + np.eye(8) * dt
        self.predicted_at = sec

    def box(self):
        center = self.state[:2]
        half = np.maximum(1, self.state[2:4]) / 2
        return np.r_[center - half, center + half]

    def update(self, box, sec):
        gain = np.linalg.solve(self.cov[:4, :4] + np.eye(4)*4, self.cov[:4]).T
        self.state += gain @ (measurement(box) - self.state[:4])
        self.cov -= gain @ self.cov[:4]
        self.last_seen = sec


def associate(tracks, indices, boxes, min_iou):
    if not tracks or not len(indices):
        return []
    pred = np.array([t.box() for t in tracks])[:, None, :]
    det = boxes[indices]
    overlap = np.maximum(0, np.minimum(pred[..., 2:], det[:, 2:]) -
                         np.maximum(pred[..., :2], det[:, :2])).prod(axis=-1)
    union = ((pred[..., 2:]-pred[..., :2]).prod(axis=-1) +
             (det[:, 2:]-det[:, :2]).prod(axis=-1) - overlap)
    iou = overlap / np.maximum(union, 1e-8)
    # Penalize inadmissible edges before assignment.
    rows, cols = linear_sum_assignment(np.where(iou >= min_iou, 1-iou, 1e6))
    return [(tracks[r], indices[c]) for r, c in zip(rows, cols) if iou[r, c] >= min_iou]


def duplicate_evidence(box, xy, conf, reference_box, reference_xy, reference_conf):
    """Conservative duplicate evidence; distances are relative to reference torso."""
    intersection = np.maximum(0, np.minimum(box[2:], reference_box[2:]) -
                              np.maximum(box[:2], reference_box[:2])).prod()
    area = np.maximum(0, box[2:] - box[:2]).prod()
    containment = float(intersection / max(area, 1e-8))
    result = {'containment': containment, 'joints': [], 'max_normalized_distance': None}
    if containment <= .9:
        return False, 'containment', result
    # Both shoulders and both hips are needed to define a stable torso scale.
    torso = [5, 6, 11, 12]
    if any(reference_conf[j] < .5 for j in torso):
        return False, 'reference_torso_missing', result
    scale = np.linalg.norm((reference_xy[5] + reference_xy[6] -
                            reference_xy[11] - reference_xy[12]) / 2)
    if scale < 1:
        return False, 'reference_torso_too_small', result
    joints = [j for j in (5, 6, 7, 8, 9, 10, 11, 12)
              if conf[j] >= .5 and reference_conf[j] >= .5]
    result['joints'] = joints
    if len(joints) < 4 or not any(j in joints for j in (5, 6)) or not any(j in joints for j in (11, 12)):
        return False, 'insufficient_joints', result
    distances = np.linalg.norm(xy[joints] - reference_xy[joints], axis=1) / scale
    result['max_normalized_distance'] = float(np.max(distances))
    return bool(np.max(distances) <= .2), 'skeleton', result


class Tracker:
    def __init__(self, max_lost_sec=2.0):
        self.max_lost_sec = max_lost_sec
        self.tracks = []
        self.next_id = 1

    def update(self, boxes, scores, sec, *, xy=None, conf=None, duplicate_mode='none', queries=None, decision_log=None):
        self.tracks = [t for t in self.tracks if sec-t.last_seen <= self.max_lost_sec]
        for track in self.tracks:
            track.predict(sec)
        high = np.flatnonzero(scores >= 0.5)
        low = np.flatnonzero((scores >= 0.1) & (scores < 0.5))
        matches = associate(self.tracks, high, boxes, 0.2)
        used = {t for t, _ in matches}
        active = [t for t in self.tracks if t.visible and t not in used]
        matches += associate(active, low, boxes, 0.5)
        # Preserve predicted boxes before updates so a candidate that could match
        # another existing ID is never discarded as a duplicate.
        predicted = [(t, t.box().copy()) for t in self.tracks]
        for track in self.tracks:
            track.visible = False
        assigned = {}
        for track, i in matches:
            track.update(boxes[i], sec)
            track.visible = True
            assigned[i] = track.ident
        for i in high:
            if i not in assigned:
                if duplicate_mode != 'none' and xy is not None and conf is not None:
                    references = [(t, j) for t, j in matches if scores[j] >= scores[i]]
                    possible = []
                    for t, b in predicted:
                        inter = np.maximum(0, np.minimum(b[2:], boxes[i, 2:]) - np.maximum(b[:2], boxes[i, :2])).prod()
                        union = np.maximum(0, b[2:] - b[:2]).prod() + np.maximum(0, boxes[i, 2:] - boxes[i, :2]).prod() - inter
                        if inter / max(union, 1e-8) >= .2:
                            possible.append(t)
                    evidence = []
                    for t, j in references:
                        ok, reason, details = duplicate_evidence(boxes[i], xy[i], conf[i], boxes[j], xy[j], conf[j])
                        if duplicate_mode == 'containment':
                            ok = details['containment'] > .9
                        evidence.append((t, j, ok, reason, details))
                    eligible = [e for e in evidence if e[2]]
                    overlapping = [e for e in evidence if e[4]['containment'] > .9]
                    suppress = len(eligible) == 1 and len(overlapping) == 1 and all(t is eligible[0][0] for t in possible)
                    if decision_log is not None:
                        decision_log({'sec': sec, 'query': None if queries is None else int(queries[i]),
                                      'score': float(scores[i]), 'box': boxes[i].tolist(),
                                      'xy': xy[i].tolist(), 'confidence': conf[i].tolist(),
                                      'decision': 'suppress' if suppress else 'new_id',
                                      'possible_ids': [t.ident for t in possible],
                                      'references': [{'track_id': t.ident, 'query': None if queries is None else int(queries[j]),
                                                      'score': float(scores[j]), 'box': boxes[j].tolist(),
                                                      'xy': xy[j].tolist(), 'confidence': conf[j].tolist(),
                                                      'match': bool(ok), 'reason': reason, **d}
                                                     for t, j, ok, reason, d in evidence]})
                    if suppress:
                        continue
                track = Track(self.next_id, boxes[i], sec)
                self.next_id += 1
                self.tracks.append(track)
                assigned[i] = track.ident
        return assigned
