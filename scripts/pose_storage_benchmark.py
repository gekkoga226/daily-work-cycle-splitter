"""Measure the planned 8-hour row count with synthetic coordinate/confidence noise."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tas_proto.schemas import PARQUET_OPTIONS, TRACKS


def measure(reference, cache):
    rows = pq.read_table(reference).to_pylist()
    seeds = {}
    for row in rows:
        seeds.setdefault(row["track_id"], row)
        if len(seeds) == 3:
            break
    if len(seeds) < 3:
        raise ValueError("Supply a synthetic extraction with three tracks")
    base = np.array([r["keypoints"] for r in seeds.values()])
    boxes = np.array([r["bbox_xyxy"] for r in seeds.values()])
    rng = np.random.default_rng(20261221)
    count = 8 * 3600 * 2 * 3
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as work:
        output = Path(work) / "simulated.parquet"
        with pq.ParquetWriter(output, TRACKS, **PARQUET_OPTIONS) as writer:
            for first in range(0, count, 4096):
                indices = np.arange(first, min(first + 4096, count))
                person = indices % 3
                sample = indices // 3
                points = base[person].copy()
                # Integer-pixel observations in a simulated 1920 x 1080 camera.
                scale = [1920, 1080]
                px = points[:, :, :2] * scale + rng.normal(0, 5, points[:, :, :2].shape)
                points[:, :, :2] = np.rint(px) / scale
                points[:, :, 2] += rng.normal(0, .03, points[:, :, 2].shape)
                coords = pa.array(np.clip(points, 0, 1).astype("float32").ravel())
                kp = pa.FixedSizeListArray.from_arrays(pa.FixedSizeListArray.from_arrays(coords, 3), 17)
                noisy_boxes = boxes[person] + rng.normal(0, .001, (len(indices), 4))
                bbox = pa.FixedSizeListArray.from_arrays(pa.array(noisy_boxes.astype("float32").ravel()), 4)
                columns = [sample / 2, sample // 7200, sample % 7200 * 15, person + 1, bbox,
                           rng.uniform(.7, 1., len(indices)), kp]
                writer.write_table(pa.Table.from_arrays(columns, schema=TRACKS))
        assert pq.read_metadata(output).num_rows == count
        size = output.stat().st_size
        print(f"{count} rows, {size} bytes, {size/count:.2f} bytes/row")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/tmp"))
    args = parser.parse_args()
    measure(args.reference, args.cache)
