"""Evaluate detected cycle candidates against ground-truth intervals."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import schemas
from .files import read_json, write_json


def load_truth_csv(path):
    """Load ground-truth intervals from CSV (columns: start_sec, end_sec, optional cycle_id)."""
    path = Path(path)
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Ground-truth CSV has no header row")
        fields = {name.strip() for name in reader.fieldnames if name}
        if not {"start_sec", "end_sec"}.issubset(fields):
            raise ValueError("Ground-truth CSV requires start_sec and end_sec columns")
        for idx, raw in enumerate(reader, 1):
            norm = {k.strip(): (v.strip() if isinstance(v, str) else "") for k, v in raw.items() if k}
            if not norm.get("start_sec") and not norm.get("end_sec"):
                continue
            start = float(norm["start_sec"])
            end = float(norm["end_sec"])
            if not (schemas.number(start) and schemas.number(end) and 0 <= start < end):
                raise ValueError(f"Invalid interval at ground-truth row {idx}")
            rows.append({
                "truth_id": norm.get("cycle_id") or norm.get("truth_id") or f"GT-{idx:03}",
                "start_sec": round(start, 6),
                "end_sec": round(end, 6),
                "duration_sec": round(end - start, 6),
            })
    return rows


def tiou(start_a, end_a, start_b, end_b):
    overlap = max(0.0, min(end_a, end_b) - max(start_a, start_b))
    union = max(end_a, end_b) - min(start_a, start_b)
    return 0.0 if union <= 0.0 else overlap / union


def evaluate_intervals(candidates, truth, *, tiou_threshold=0.5):
    """One-to-one maximum-tIoU matching between ground-truth and candidate intervals."""
    if not (schemas.number(tiou_threshold) and 0.0 < tiou_threshold <= 1.0):
        raise ValueError("tiou_threshold must be in (0, 1]")
    n_truth = len(truth)
    n_pred = len(candidates)
    matched_pairs = []
    matched_truth_idx = set()
    matched_pred_idx = set()

    if n_truth > 0 and n_pred > 0:
        weights = np.zeros((n_truth, n_pred), dtype=np.float64)
        for i, gt in enumerate(truth):
            for j, cand in enumerate(candidates):
                weights[i, j] = tiou(gt["start_sec"], gt["end_sec"], cand["start_sec"], cand["end_sec"])
        row_ind, col_ind = linear_sum_assignment(weights, maximize=True)
        for i, j in zip(row_ind.tolist(), col_ind.tolist()):
            score = float(weights[i, j])
            if score >= tiou_threshold:
                gt = truth[i]
                cand = candidates[j]
                start_err = abs(gt["start_sec"] - cand["start_sec"])
                end_err = abs(gt["end_sec"] - cand["end_sec"])
                matched_truth_idx.add(i)
                matched_pred_idx.add(j)
                matched_pairs.append({
                    "truth_id": gt["truth_id"],
                    "cycle_id": cand.get("cycle_id", f"PRED-{j + 1:03}"),
                    "tiou": round(score, 6),
                    "gt_start_sec": gt["start_sec"],
                    "gt_end_sec": gt["end_sec"],
                    "pred_start_sec": cand["start_sec"],
                    "pred_end_sec": cand["end_sec"],
                    "start_error_sec": round(start_err, 6),
                    "end_error_sec": round(end_err, 6),
                    "confidence": cand.get("confidence"),
                    "triage_level": cand.get("triage_level"),
                })

    matched_pairs.sort(key=lambda item: item["gt_start_sec"])
    errors = [err for m in matched_pairs for err in (m["start_error_sec"], m["end_error_sec"])]
    err_arr = np.asarray(errors, dtype=np.float64)

    matched_count = len(matched_pairs)
    false_positives = n_pred - matched_count
    false_negatives = n_truth - matched_count
    recall = (matched_count / n_truth) if n_truth > 0 else None
    precision = (matched_count / n_pred) if n_pred > 0 else None

    if len(err_arr) > 0:
        within_1s_count = int(np.sum(err_arr <= 1.0 + 1e-9))
        within_05s_count = int(np.sum(err_arr <= 0.5 + 1e-9))
        median_sec = round(float(np.median(err_arr)), 6)
        p95_sec = round(float(np.percentile(err_arr, 95)), 6)
        max_sec = round(float(np.max(err_arr)), 6)
        within_1s_rate = round(within_1s_count / len(err_arr), 6)
        within_05s_rate = round(within_05s_count / len(err_arr), 6)
    else:
        within_1s_count = 0
        within_05s_count = 0
        median_sec = None
        p95_sec = None
        max_sec = None
        within_1s_rate = None
        within_05s_rate = None

    unmatched_truth = [truth[i] for i in range(n_truth) if i not in matched_truth_idx]
    fp_cycles = [
        {
            "cycle_id": candidates[j].get("cycle_id", f"PRED-{j + 1:03}"),
            "start_sec": candidates[j]["start_sec"],
            "end_sec": candidates[j]["end_sec"],
            "confidence": candidates[j].get("confidence"),
            "triage_level": candidates[j].get("triage_level"),
        }
        for j in range(n_pred)
        if j not in matched_pred_idx
    ]

    return {
        "tiou_threshold": tiou_threshold,
        "truth_count": n_truth,
        "predicted_count": n_pred,
        "matched_count": matched_count,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "recall": round(recall, 6) if recall is not None else None,
        "precision": round(precision, 6) if precision is not None else None,
        "boundary_count": len(errors),
        "boundary_error_median_sec": median_sec,
        "boundary_error_within_1s_count": within_1s_count,
        "boundary_error_within_1s_rate": within_1s_rate,
        "boundary_error_within_05s_count": within_05s_count,
        "boundary_error_within_05s_rate": within_05s_rate,
        "boundary_error_p95_sec": p95_sec,
        "boundary_error_max_sec": max_sec,
        "matches": matched_pairs,
        "unmatched_truth": unmatched_truth,
        "false_positive_cycles": fp_cycles,
    }


def evaluate_files(candidates_path, truth_csv_path, *, tiou_threshold=0.5, exclude_ng=False, review_statuses=None):
    """Evaluate candidates.json against ground-truth CSV."""
    doc = read_json(candidates_path)
    schemas.candidates(doc)
    rows = doc["candidates"]
    if exclude_ng and review_statuses:
        rows = [r for r in rows if review_statuses.get(r["cycle_id"], {}).get("status") != "ng"]
    truth = load_truth_csv(truth_csv_path)
    result = evaluate_intervals(rows, truth, tiou_threshold=tiou_threshold)
    result["run_id"] = doc["run_id"]
    result["stage"] = doc["stage"]
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate candidates.json against ground-truth CSV using 1-to-1 tIoU matching"
    )
    parser.add_argument("candidates", type=Path, help="Path to candidates.json or candidates_coarse.json")
    parser.add_argument("truth_csv", type=Path, help="Path to ground-truth CSV (start_sec, end_sec)")
    parser.add_argument("--tiou", type=float, default=0.5, help="Minimum tIoU for a match (default: 0.5)")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    result = evaluate_files(args.candidates, args.truth_csv, tiou_threshold=args.tiou)
    if args.output:
        write_json(args.output, result, indent=2)
    recall_str = f"{result['recall'] * 100:.1f}%" if result["recall"] is not None else "N/A"
    med_str = f"{result['boundary_error_median_sec']:.3f}s" if result["boundary_error_median_sec"] is not None else "N/A"
    at1s_str = (
        f"{result['boundary_error_within_1s_rate'] * 100:.1f}%"
        if result["boundary_error_within_1s_rate"] is not None
        else "N/A"
    )
    p95_str = f"{result['boundary_error_p95_sec']:.3f}s" if result["boundary_error_p95_sec"] is not None else "N/A"
    print(
        f"Recall: {recall_str} ({result['matched_count']}/{result['truth_count']}) | "
        f"FP: {result['false_positives']} | "
        f"Boundary error median={med_str}, @1s={at1s_str}, P95={p95_str}"
    )


if __name__ == "__main__":
    main()
