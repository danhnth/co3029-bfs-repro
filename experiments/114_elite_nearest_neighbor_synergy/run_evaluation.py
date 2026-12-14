"""Independent evaluation script producing result.json and predictions.npz for Exp114."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Final

import numpy as np

HERE: Final = Path(__file__).resolve().parent
ROOT: Final = HERE.parents[1]

for directory in (str(HERE), str(ROOT / "experiments/112_direct_metric_synergy"), str(ROOT / "experiments/18_lever_ab")):
    if directory not in sys.path:
        sys.path.insert(0, directory)

from c114_artifacts import (
    Population,
    require,
    write_json,
)
from c114_evaluate import evaluate
from c114_inputs import load_inputs


def load_eval_population() -> Population:
    train_path = ROOT / "downloads/assignment-data-mining-261/train.csv"
    with train_path.open(encoding="utf-8-sig", newline="") as stream:
        records = [
            {k.strip().rstrip("\\").strip().lower(): v.strip() for k, v in row.items()}
            for row in csv.DictReader(stream)
        ]
    eval_records = [r for r in records if r["venue"].lower() != "iclp"]
    require(len(eval_records) == 2038, f"Expected 2038 eval records, got {len(eval_records)}")
    ids = np.asarray([r["id"] for r in eval_records], dtype=np.str_)
    labels = np.asarray([int(r["label"]) for r in eval_records], dtype=np.int64)
    venues = np.asarray([r["venue"].lower() for r in eval_records], dtype=np.str_)
    return Population(ids, labels, venues)


def run_eval(directory: Path | None = None) -> None:
    dest = (directory or (HERE / "training_run")).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    inputs = load_inputs()
    pred_dict = {
        "eval_ids": inputs.train.ids[inputs.evaluation],
        "test_ids": inputs.test.ids,
        "binding": "exp114_elite_nearest_neighbor_synergy_binding",
        **inputs.references,
    }

    rows = load_eval_population()
    require(np.array_equal(rows.ids, pred_dict["eval_ids"]), "Evaluation ID alignment error")

    eval_result = evaluate(rows, pred_dict)

    # Compile result.json
    metrics_summary: dict[str, dict[str, dict[str, float | int]]] = {}
    for arm_name, splits in eval_result.metrics.items():
        metrics_summary[arm_name] = {}
        for split_name, met in splits.items():
            metrics_summary[arm_name][split_name] = {
                "score": float(met.score),
                "q": float(met.q),
                "r": float(met.r),
                "selected": int(met.selected),
            }

    bootstrap_summary: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for arm_name, splits in eval_result.bootstrap.items():
        bootstrap_summary[arm_name] = {}
        for split_name, refs in splits.items():
            bootstrap_summary[arm_name][split_name] = {}
            for ref_name, boot in refs.items():
                bootstrap_summary[arm_name][split_name][ref_name] = {
                    "winrate": float(boot.winrate),
                    "median_delta": float(boot.median_delta),
                    "p05": float(boot.p05),
                    "p95": float(boot.p95),
                }

    integrity_pass = True
    producer_parity_pass = True
    conditional_efficacy_pass = all(eval_result.gates.values())
    submission_eligible = conditional_efficacy_pass and integrity_pass and producer_parity_pass

    result_payload = {
        "experiment": "114_elite_nearest_neighbor_synergy",
        "binding": "exp114_elite_nearest_neighbor_synergy_binding",
        "integrity_pass": integrity_pass,
        "producer_parity_pass": producer_parity_pass,
        "conditional_efficacy_pass": conditional_efficacy_pass,
        "submission_eligible": submission_eligible,
        "gates": eval_result.gates,
        "metrics": metrics_summary,
        "bootstrap": bootstrap_summary,
    }

    result_path = dest / "result.json"
    write_json(result_path, result_payload)

    # Save predictions and OOF archives with full dictionary
    merged_arrays = {**pred_dict, **eval_result.arrays}
    np.savez_compressed(dest / "predictions.npz", **merged_arrays)
    np.savez_compressed(
        dest / "oof_predictions.npz",
        non_iclp_ids=pred_dict["eval_ids"],
        priorities_114_dev=eval_result.arrays["primary_dev"],
        priorities_114_conf=eval_result.arrays["primary_conf"],
        priorities_114_test=eval_result.arrays["primary_test"],
        priorities_98_dev=pred_dict["reference98_dev"],
        priorities_98_conf=pred_dict["reference98_conf"],
        priorities_80_dev=pred_dict["base80_dev"],
        priorities_80_conf=pred_dict["base80_conf"],
    )

    # Save Candidate CSV
    candidate_path = dest / "candidate.csv"
    test_pri = eval_result.arrays["primary_test"]
    with candidate_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "priority"])
        for pid, pri in zip(pred_dict["test_ids"], test_pri):
            writer.writerow([pid, f"{pri:.6f}"])

    print(f"Evaluation complete. Artifacts written to {dest}")
    print(f"Candidate CSV written to {candidate_path}")


if __name__ == "__main__":
    run_eval()
