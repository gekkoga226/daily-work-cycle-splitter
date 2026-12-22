"""COCO-17 observations and seat-relative features in the reference image plane."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
import pyarrow as pa


JOINTS = {"left_wrist": 9, "right_wrist": 10, "left_elbow": 7, "right_elbow": 8}
FEATURE_TYPE = pa.struct([
    *((f"{joint}_{axis}", pa.float32()) for joint in JOINTS for axis in ("x", "y")),
    ("left_wrist_speed", pa.float32()), ("right_wrist_speed", pa.float32()),
    ("hands_distance", pa.float32()), ("trunk_tilt_rad", pa.float32()),
    ("left_arm_raised", pa.bool_()), ("right_arm_raised", pa.bool_()),
])


class Regions:
    def __init__(self, doc, seat_id):
        self.camera_id = doc["camera_id"]
        self.resolution = np.asarray(doc["reference_resolution"])
        zones = sorted(doc["zones"], key=lambda z: z["priority"])
        seats = [z for z in zones if z["role"] == "workstation"]
        if seat_id is None and len(seats) == 1:
            seat_id = seats[0]["zone_id"]
        self.seat = next((z for z in seats if z["zone_id"] == seat_id), None)
        if self.seat is None:
            raise ValueError("Select a workstation with --seat-zone-id")
        self.polygons = [(z, np.asarray(z["polygon_norm"], dtype=np.float32)) for z in zones]
        self.center = np.mean(self.seat["polygon_norm"], axis=0) * self.resolution
        self.active_ids = [z["zone_id"] for z in zones if z["role"] != "aisle"
                           and (z["role"] != "workstation" or z == self.seat)]

    def locate(self, point):
        for zone, polygon in self.polygons:
            if cv2.pointPolygonTest(polygon, tuple(point), False) >= 0:
                return zone["zone_id"]
        return None


@dataclass
class Observation:
    xy: np.ndarray
    valid: np.ndarray
    box: np.ndarray
    zone: str | None
    anchor: np.ndarray | None

    @classmethod
    def from_row(cls, row, regions):
        pose = np.array(row["keypoints"], dtype=float)
        box = np.array(row["bbox_xyxy"], dtype=float)
        if not ((0 <= pose) & (pose <= 1)).all() or not ((0 <= box) & (box <= 1)).all():
            raise ValueError("Invalid normalized pose or box")
        valid = pose[:, 2] >= 0.5
        anchor = None
        for left, right in ((15, 16), (11, 12)):
            if valid[left] and valid[right]:
                anchor = (pose[left, :2] + pose[right, :2]) / 2
                break
        zone = regions.locate(anchor) if anchor is not None else None
        return cls(pose[:, :2] * regions.resolution, valid, box, zone,
                   None if anchor is None else anchor * regions.resolution)

    @property
    def usable(self):
        return self.anchor is not None and self.valid.sum() >= 9

    def facing(self):
        # Projected shoulder span / torso length is a frontal-view proxy.
        if not self.valid[[5, 6, 11, 12]].all():
            return 0.
        torso = self.xy[5:7].mean(axis=0) - self.xy[11:13].mean(axis=0)
        return abs(self.xy[5, 0] - self.xy[6, 0]) / max(1., np.linalg.norm(torso))

    def overlaps(self, other):
        a, b = self.box, other.box
        intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
        union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
        return union > 0 and intersection / union >= 0.65

    def features(self, previous, dt):
        values = dict.fromkeys(field.name for field in FEATURE_TYPE)
        if not self.valid[5:7].all():
            return values
        neck = self.xy[5:7].mean(axis=0)
        scale = np.linalg.norm(self.xy[5] - self.xy[6])
        if self.valid[11:13].all():
            trunk = neck - self.xy[11:13].mean(axis=0)
            if np.linalg.norm(trunk) > 1e-6:
                values["trunk_tilt_rad"] = math.atan2(trunk[0], -trunk[1])
                if scale <= 1e-6:
                    scale = np.linalg.norm(trunk)
        if scale <= 1e-6:
            return values
        for joint, idx in JOINTS.items():
            if not self.valid[idx]:
                continue
            x, y = (self.xy[idx] - neck) / scale
            values[joint + "_x"], values[joint + "_y"] = x, y
            if idx in (9, 10):
                side = joint.split("_")[0]
                values[side + "_arm_raised"] = bool(self.xy[idx, 1] < self.xy[idx - 4, 1])
                if previous and previous[joint + "_x"] is not None:
                    values[joint + "_speed"] = math.hypot(x - previous[joint + "_x"],
                                                         y - previous[joint + "_y"]) / dt
        if self.valid[9:11].all():
            values["hands_distance"] = np.linalg.norm(self.xy[9] - self.xy[10]) / scale
        return values
