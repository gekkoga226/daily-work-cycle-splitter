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


class Tracker:
    def __init__(self, max_lost_sec=2.0):
        self.max_lost_sec = max_lost_sec
        self.tracks = []
        self.next_id = 1

    def update(self, boxes, scores, sec):
        self.tracks = [t for t in self.tracks if sec-t.last_seen <= self.max_lost_sec]
        for track in self.tracks:
            track.predict(sec)
        high = np.flatnonzero(scores >= 0.5)
        low = np.flatnonzero((scores >= 0.1) & (scores < 0.5))
        matches = associate(self.tracks, high, boxes, 0.2)
        used = {t for t, _ in matches}
        active = [t for t in self.tracks if t.visible and t not in used]
        matches += associate(active, low, boxes, 0.5)
        for track in self.tracks:
            track.visible = False
        assigned = {}
        for track, i in matches:
            track.update(boxes[i], sec)
            track.visible = True
            assigned[i] = track.ident
        for i in high:
            if i not in assigned:
                track = Track(self.next_id, boxes[i], sec)
                self.next_id += 1
                self.tracks.append(track)
                assigned[i] = track.ident
        return assigned
