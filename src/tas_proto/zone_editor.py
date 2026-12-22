import argparse
from pathlib import Path

from . import schemas
from .files import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description="Create a zones.json to edit in normalized coordinates, or validate it")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("path", type=Path)
    init.add_argument("--camera-id", required=True)
    init.add_argument("--resolution", type=int, nargs=2, required=True, metavar=("WIDTH", "HEIGHT"))
    check = commands.add_parser("validate")
    check.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "init":
        if args.path.exists():
            parser.error(f"File already exists: {args.path}")
        doc = dict(schema_version="1.0", camera_id=args.camera_id, reference_resolution=args.resolution,
                   anchor_point_rule="hip_or_ankle_midpoint", zones=[dict(
                       zone_id="workstation_main", name="Workstation", role="workstation",
                       priority=1, min_dwell_sec=2.0, polygon_norm=[[0.25, 0.4], [0.75, 0.4],
                                                                  [0.75, 0.9], [0.25, 0.9]])])
    else:
        doc = read_json(args.path)
    schemas.zones(doc)
    if args.command == "init":
        write_json(args.path, doc, indent=2)
    print(f"{args.path}: {len(doc['zones'])} valid zone(s)")
