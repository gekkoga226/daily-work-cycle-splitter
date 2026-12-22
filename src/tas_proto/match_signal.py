"""Shared, masked seat observations for coarse matching and boundary windows."""
from dataclasses import dataclass
import math

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numba import njit

POSE = ("left_wrist_x", "left_wrist_y", "right_wrist_x", "right_wrist_y",
        "left_elbow_y", "right_elbow_y", "hands_distance", "trunk_tilt_rad")
COLUMNS = ["timeline_sec", "seat_zone_id", "active_zone_id", "occupancy_state",
           "pose_features", "pose_missing", "recording_gap", "worker_handover", "valid_pose_ratio"]


@dataclass
class Signal:
    times: np.ndarray
    x: np.ndarray
    gap: np.ndarray
    handover: np.ndarray
    quality: np.ndarray
    fps: float
    wrists: np.ndarray | None = None
    camera: bytes | None = None

    def take(self, indices):
        return Signal(self.times[indices], self.x[indices], self.gap[indices],
                      self.handover[indices], self.quality[indices], self.fps,
                      None if self.wrists is None else self.wrists[indices], self.camera)

    def interval(self, start, end):
        return self.take(slice(*self.times.searchsorted([start-1e-8, end-1e-8])))

    def seconds(self):
        # One sample per second of the reference/recording, preserving its time origin.
        if self.fps <= 1 or not len(self.times):
            return self
        times = np.arange(self.times[0], self.times[-1]+1/self.fps-1e-8, 1.)
        idx = np.minimum(np.rint((times-self.times[0])*self.fps).astype(int), len(self.times)-1)
        sampled = self.take(idx)
        sampled.fps = 1.
        return sampled


def from_table(table, zones, fps):
    times = table["timeline_sec"].to_numpy().astype(float)
    if not np.isfinite(times).all() or (len(times)>1 and
            not np.allclose(np.diff(times), 1/fps, atol=1e-6, rtol=0)):
        raise ValueError("Expected a continuous, ordered seat sampling grid")
    x = np.full((len(times), len(POSE)+1), np.nan)
    features = table["pose_features"].combine_chunks()
    missing = table["pose_missing"].to_numpy().astype(bool)
    for i, name in enumerate(POSE, 1):
        values = pc.struct_field(features, name).to_numpy(zero_copy_only=False)
        x[:, i] = np.where(missing, np.nan, values)
    for i, (zone, state) in enumerate(zip(table["active_zone_id"].to_pylist(),
                                          table["occupancy_state"].to_pylist())):
        if state == "empty":
            x[i, 0] = 0
        elif zone is not None and state != "occluded":
            x[i, 0] = zones.setdefault(zone, len(zones)+1)
    gap = table["recording_gap"].to_numpy().astype(bool)
    x[gap] = np.nan
    quality = np.nan_to_num(table["valid_pose_ratio"].to_numpy(), nan=0.)
    quality[missing | gap] = 0
    wrists = None
    camera = (table.schema.metadata or {}).get(b"tas.camera_id")
    if camera and "wrist_xy" in table.column_names and table["wrist_xy"].null_count < len(times):
        wrists = np.full((len(times), 2, 2), np.nan)
        primary = table["primary_track_id"].to_numpy()
        track = table["wrist_track_id"].to_numpy()
        coords = table["wrist_xy"].to_pylist()
        confirmed = np.nan
        for i in reversed(range(len(times))):
            if gap[i] or not np.isfinite(track[i]):
                confirmed = np.nan
            elif track[i] == primary[i] or track[i] == confirmed:
                confirmed = track[i]
                wrists[i] = np.reshape(coords[i], (2, 2))
            else:
                confirmed = np.nan
    return Signal(times, x, gap, table["worker_handover"].to_numpy().astype(bool), quality, fps,
                  wrists, camera)


def load_signal(path, seat, zones, window=None):
    predicates = [("seat_zone_id", "=", seat)]
    if window is not None:
        predicates += [("timeline_sec", ">=", window[0]), ("timeline_sec", "<", window[1])]
    names = pq.read_schema(path).names
    extra = ["wrist_xy", "wrist_track_id", "primary_track_id"] if "wrist_xy" in names else []
    table = pq.read_table(path, columns=COLUMNS + extra, filters=predicates)
    fps = float((table.schema.metadata or {}).get(b"tas.fps", b"nan"))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Seat states require tas.fps metadata")
    return from_table(table, zones, fps)


@njit
def distance(a, b):
    """Bounded shoulder-width pose error plus categorical location disagreement."""
    total = 0.
    weight = 0.
    if np.isfinite(a[0]) and np.isfinite(b[0]):
        if (a[0] == 0) != (b[0] == 0):
            return 1.
        total = 4. * (a[0] != b[0])
        weight = 4.
    for k in range(1, len(a)):
        if np.isfinite(a[k]) and np.isfinite(b[k]):
            total += min(1., abs(a[k]-b[k]))
            weight += 1.
    return total/weight if weight else .45


@njit
def profile_cost(ref, query, center, offsets, positions, scales):
    """Compare short profiles on a grid, allowing local speed variation.

    Offsets address reference samples relative to center. query positions may be
    exclusive end indices. Missing samples cannot supply anchor support.
    """
    costs = np.full(len(positions), np.inf)
    ref_valid = np.array([np.isfinite(row).any() for row in ref])
    query_valid = np.array([np.isfinite(row).any() for row in query])
    for j, pos in enumerate(positions):
        for scale in scales:
            total, weight, support = 0., 0., 0
            for off in offsets:
                a = center + off
                b = pos + int(np.floor(off*scale + .5))
                if a < 0 or a >= len(ref) or not ref_valid[a]:
                    continue
                weight += 1
                if b < 0 or b >= len(query) or not query_valid[b]:
                    total += .65
                else:
                    support += 1
                    total += distance(ref[a], query[b])
            if weight >= 2 and support >= .65 * weight:
                costs[j] = min(costs[j], total/weight)
    return costs

