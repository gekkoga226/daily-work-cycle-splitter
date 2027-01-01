from __future__ import annotations

import argparse
import csv
import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median, quantiles

from .media import write_json


@dataclass(frozen=True)
class Match:
    count: int
    error: float
    timestamp_error: float = 0.0
    previous: Match | None = None


def match_boundaries(truth: list[float], predicted: list[float], tolerance: float) -> list[float]:
    """Maximize one-to-one matches, then minimize absolute error for those matches."""
    empty = Match(0, 0.0)
    tree = [empty] * (len(predicted) + 1)

    def better(a, b):
        return (a.count, -a.error) > (b.count, -b.error)

    def prefix(end):
        best = empty
        while end:
            if better(tree[end], best):
                best = tree[end]
            end -= end & -end
        return best

    # Absolute-distance matching on a line has an optimal non-crossing solution.
    # Each tree entry holds a best prefix of predictions. Defer updates until all
    # edges for this truth boundary are scored, so it cannot be matched twice.
    for target in truth:
        pending = []
        for index in range(bisect_left(predicted, target - tolerance - 1e-9),
                           bisect_right(predicted, target + tolerance + 1e-9)):
            error = round(predicted[index] - target, 9)
            best = prefix(index)
            pending.append((index + 1, Match(best.count + 1, best.error + abs(error), error, best)))
        for index, item in pending:
            while index < len(tree):
                if better(item, tree[index]):
                    tree[index] = item
                index += index & -index

    best = prefix(len(predicted))
    errors = []
    while best.previous is not None:
        errors.append(best.timestamp_error)
        best = best.previous
    return list(reversed(errors))


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"start_s", "end_s", "label"} <= set(rows.fieldnames or []):
            raise ValueError("CSV needs start_s,end_s,label columns")
        return list(rows)


def intervals(rows: list[dict], duration: float) -> list[tuple[float, float, str]]:
    result = []
    for row in rows:
        start, end, label = float(row["start_s"]), float(row["end_s"]), row["label"]
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end or not label:
            raise ValueError("Every interval needs finite times with 0 <= start_s < end_s and a label")
        if start < duration:
            result.append((round(start, 6), round(min(end, duration), 6), str(label)))
    return sorted(row for row in result if row[0] < row[1])


def align_labels(truth, predicted):
    events = defaultdict(list)
    for track, rows in enumerate((truth, predicted)):
        for start, end, label in rows:
            events[start].append((track, label, 1))
            events[end].append((track, label, -1))
    active = [Counter(), Counter()]
    annotated_s = correctly_labeled_s = 0.0
    points = sorted(events)
    for start, end in zip(points, points[1:]):
        for track, label, change in events[start]:
            active[track][label] += change
            if active[track][label] == 0:
                del active[track][label]
        if active[0]:
            annotated_s += end - start
            if active[0].keys() & active[1].keys():
                correctly_labeled_s += end - start
    return correctly_labeled_s, annotated_s


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def score(truth_rows: list[dict], predicted_rows: list[dict], duration: float) -> dict:
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Evaluation duration must be finite and positive")
    truth, predicted = intervals(truth_rows, duration), intervals(predicted_rows, duration)
    if any(a[1] > b[0] for a, b in zip(predicted, predicted[1:])):
        raise ValueError("Predicted main timeline must not overlap")
    interior = lambda rows: sorted({time for a, b, _ in rows for time in (a, b) if 0 < time < duration})
    reference, estimated = interior(truth), interior(predicted)
    by_tolerance = {}
    for tolerance in (1, 2, 5):
        errors = match_boundaries(reference, estimated, tolerance)
        matched = len(errors)
        by_tolerance[str(tolerance)] = {
            "matched": matched, "missed": len(reference) - matched, "false_positives": len(estimated) - matched,
            "match_rate": ratio(matched, len(reference)), "precision": ratio(matched, len(estimated)),
            "f1": ratio(2 * matched, len(reference) + len(estimated)),
        }
    absolute = [abs(value) for value in errors]
    correct, annotated = align_labels(truth, predicted)
    unknown = sum(end - start for start, end, label in predicted if label == "unknown")
    covered = sum(end - start for start, end, _ in predicted)
    return {"duration_s": duration, "truth_boundaries": len(reference), "predicted_boundaries": len(estimated),
            "by_tolerance_s": by_tolerance, "error_pair_tolerance_s": 5,
            "median_abs_error_s": median(absolute) if absolute else None,
            "p95_abs_error_s": quantiles(absolute, n=100, method="inclusive")[94] if len(absolute) > 1
            else next(iter(absolute), None), "annotated_s": annotated, "correctly_labeled_s": correct,
            "label_agreement": ratio(correct, annotated), "predicted_unknown_s": unknown,
            "predicted_uncovered_s": max(0, duration - covered)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a main timeline against reference intervals")
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, help="Evaluate only the opening duration (seconds)")
    args = parser.parse_args()
    try:
        truth = read_csv(args.truth)
        if args.prediction.suffix.lower() == ".json":
            timeline = json.loads(args.prediction.read_text(encoding="utf-8"))
            predicted = timeline["main"]
            duration = timeline["duration_s"]
        else:
            predicted = read_csv(args.prediction)
            duration = max(float(row["end_s"]) for row in truth + predicted)
        if args.duration is not None:
            duration = args.duration
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, score(truth, predicted, duration))
        return 0
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
