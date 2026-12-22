"""Add one human-reviewed positive or negative interval to a template bank."""
import argparse
from pathlib import Path

from . import schemas
from .files import read_json, write_json
from .tas_match import reference_path, relative, templates


def add(candidates, cycle_id, output, template_id, label, *, start=None, end=None,
        fine_states=None, timeline=None, zones=None):
    doc = read_json(candidates)
    schemas.candidates(doc)
    if label not in ("positive", "negative"):
        raise ValueError("Expected reviewed candidate label")
    row = next((c for c in doc["candidates"] if c["cycle_id"] == cycle_id), None)
    if row is None:
        raise ValueError("Unknown cycle_id")
    states = (candidates.parent/doc["states_path"]).resolve()
    definition = candidates.parent/doc["template_path"]
    original = templates(definition)
    base = next(t for t in original if t["template_id"] == row["template_id"])
    a = row["start_sec"] if start is None else start
    b = row["end_sec"] if end is None else end
    if not (schemas.number(a) and schemas.number(b) and 0 <= a < b):
        raise ValueError("Invalid reviewed interval")
    optional = dict(fine_states_path=fine_states, timeline_path=timeline, zones_path=zones)
    item = {**base, "states_path":relative(states,output.parent), "source_video_run":doc["run_id"],
            "template_id":template_id, "start_sec":a, "end_sec":b, "duration_sec":b-a, "label":label,
            "landmarks":[{**m, "offset_sec":m["offset_sec"]*(b-a)/base["duration_sec"]}
                         for m in base["landmarks"]], "negative_examples":[]}
    for key, path in optional.items():
        item.pop(key, None)
        if path is not None:
            item[key] = relative(path, output.parent)
    schemas.template(item)
    inputs = [states, candidates, *(p for p in optional.values() if p)]
    for t in original:
        inputs.append(reference_path(t,definition,states))
    if output.resolve() in {p.resolve() for p in inputs}:
        raise ValueError("Bank would overwrite an input")
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name+".lock")
    with lock.open("x") as handle:
        handle.write("tas-bank-add")
    try:
        if output.exists():
            if "templates" not in read_json(output):
                raise ValueError("Existing output is not a template bank")
            entries = templates(output)
        else:
            entries = []
            for t in original:
                saved = {**t, "states_path":relative(reference_path(t, definition, states), output.parent)}
                for key in optional:
                    if key in t:
                        saved[key] = relative(definition.parent/t[key], output.parent)
                entries.append(saved)
        if any(t["target_seat_zone_id"] != doc["seat_zone_id"] for t in entries):
            raise ValueError("Seat mismatch")
        existing = next((t for t in entries if t["template_id"] == template_id), None)
        if existing == item:
            return
        if existing is not None:
            raise ValueError("Template ID already exists")
        write_json(output, dict(schema_version="1.0", templates=entries+[item]), indent=2)
    finally:
        lock.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidates", type=Path)
    p.add_argument("cycle_id")
    p.add_argument("--id", required=True, dest="template_id")
    p.add_argument("--label", required=True, choices=["positive","negative"])
    p.add_argument("--bank", type=Path, default=Path("template_bank.json"))
    p.add_argument("--start-sec", type=float)
    p.add_argument("--end-sec", type=float)
    for arg in ("fine-states","timeline","zones"):
        p.add_argument("--"+arg, type=Path)
    args = p.parse_args()
    add(args.candidates, args.cycle_id, args.bank, args.template_id, args.label,
        start=args.start_sec, end=args.end_sec, fine_states=args.fine_states,
        timeline=args.timeline, zones=args.zones)


if __name__ == "__main__":
    main()

