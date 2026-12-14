"""Export script generating candidate CSV for Exp114 conditional on gate verification."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Final

import numpy as np

HERE: Final = Path(__file__).resolve().parent
ROOT: Final = HERE.parents[1]

for directory in (str(HERE), str(ROOT / "experiments/112_direct_metric_synergy"), str(ROOT / "experiments/18_lever_ab")):
    if directory not in sys.path:
        sys.path.insert(0, directory)

from c114_artifacts import digest, require
from c114_inputs import LOCKS


def export(directory: Path | None = None, write_submission: bool = False) -> Path:
    dest = (directory or (HERE / "training_run")).resolve()
    report_path = dest / "verification_report.json"
    require(report_path.exists(), "Missing verification_report.json; cannot export")
    with report_path.open(encoding="utf-8") as stream:
        report = json.load(stream)

    require(
        report.get("status") == "PASS" and report.get("passed_guards") == 11,
        f"Export refused: verification report status is {report.get('status')} ({report.get('passed_guards')}/11 guards)",
    )

    pred_path = dest / "predictions.npz"
    require(pred_path.exists(), "Missing predictions.npz archive")

    with np.load(pred_path, allow_pickle=False) as pred:
        test_ids = pred["test_ids"]
        primary_test = pred["primary_test"]

    require(len(test_ids) == len(primary_test) == 596, f"Length mismatch: {len(test_ids)} vs {len(primary_test)}")
    pos_mask = primary_test > 0
    require(int(pos_mask.sum()) == 369, f"Expected 369 positive selections, got {pos_mask.sum()}")

    pos_scores = primary_test[pos_mask]
    require(len(np.unique(pos_scores)) == 369, "Ties found in positive test scores")

    for pid in LOCKS:
        idx = np.where(test_ids == pid)[0]
        require(len(idx) == 1 and primary_test[idx[0]] > 0, f"Protected lock {pid} missing from selection")

    candidate_path = dest / "candidate.csv"
    with candidate_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "priority"])
        for tid, pri in zip(test_ids, primary_test, strict=True):
            writer.writerow([tid, f"{pri:.12f}" if pri > 0 else "0.0"])

    print(f"CANDIDATE EXPORTED: {candidate_path} (SHA-256: {digest(candidate_path)})")

    if write_submission:
        sub_path = ROOT / "submissions/exp114_elite_nearest_neighbor_synergy.csv"
        with sub_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "priority"])
            for tid, pri in zip(test_ids, primary_test, strict=True):
                writer.writerow([tid, f"{pri:.12f}" if pri > 0 else "0.0"])
        print(f"SUBMISSION EXPORTED: {sub_path} (SHA-256: {digest(sub_path)})")
        return sub_path

    return candidate_path


if __name__ == "__main__":
    sub_flag = "--submission" in sys.argv
    dir_args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dir_arg = Path(dir_args[0]) if dir_args else None
    export(dir_arg, write_submission=sub_flag)
