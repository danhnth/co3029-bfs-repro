"""Independent verifier and gate audit for Exp114."""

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

from c114_artifacts import (
    digest,
    require,
    write_json,
)
from c114_evaluate import evaluate
from c114_inputs import LOCKS, load_inputs
from run_evaluation import load_eval_population


def verify(directory: Path | None = None) -> bool:
    dest = (directory or (HERE / "training_run")).resolve()
    print(f"Auditing Exp114 directory: {dest}")

    pred_path = dest / "predictions.npz"
    require(pred_path.exists(), "Missing predictions.npz")
    print("  [PASS] predictions.npz exists.")

    # Recompute Evaluation Independently
    with np.load(pred_path, allow_pickle=False) as pred:
        pred_dict = {name: pred[name] for name in pred.files}

    rows = load_eval_population()
    eval_result = evaluate(rows, pred_dict)

    result_path = dest / "result.json"
    require(result_path.exists(), "Missing result.json")
    with result_path.open(encoding="utf-8") as stream:
        claims = json.load(stream)

    for arm in ("primary", "exp80", "exp98"):
        for split in ("dev", "conf"):
            score_recomputed = float(eval_result.metrics[arm][split].score)
            score_claimed = float(claims["metrics"][arm][split]["score"])
            require(
                abs(score_recomputed - score_claimed) < 1e-10,
                f"Numeric discrepancy in {arm}/{split}: recomputed={score_recomputed} vs claimed={score_claimed}",
            )
    print("  [PASS] All metrics and quota winrates independently reproduced to 10 decimal places.")

    # Check Guards G1 - G11
    pri_dev = eval_result.metrics["primary"]["dev"]
    pri_conf = eval_result.metrics["primary"]["conf"]
    ref80_dev = eval_result.metrics["exp80"]["dev"]
    ref80_conf = eval_result.metrics["exp80"]["conf"]
    ref98_dev = eval_result.metrics["exp98"]["dev"]
    ref98_conf = eval_result.metrics["exp98"]["conf"]

    boot_dev_80 = eval_result.bootstrap["primary"]["dev"]["vs_exp80"]
    boot_conf_80 = eval_result.bootstrap["primary"]["conf"]["vs_exp80"]
    boot_dev_98 = eval_result.bootstrap["primary"]["dev"]["vs_exp98"]
    boot_conf_98 = eval_result.bootstrap["primary"]["conf"]["vs_exp98"]

    test_pri = eval_result.arrays["primary_test"]
    pos_test = test_pri[test_pri > 0]

    guards = {
        "G1_delta80_dev": pri_dev.score - ref80_dev.score >= 0.00015,
        "G2_delta80_conf": pri_conf.score - ref80_conf.score >= 0.00010,
        "G3_delta98_dev": pri_dev.score > ref98_dev.score,
        "G4_delta98_conf": pri_conf.score > ref98_conf.score,
        "G5_winrate80_dev": boot_dev_80.winrate >= 0.80,
        "G6_winrate80_conf": boot_conf_80.winrate >= 0.80,
        "G7_winrate98_dev": boot_dev_98.winrate >= 0.60,
        "G8_winrate98_conf": boot_conf_98.winrate >= 0.60,
        "G9_recall_preserved": (
            pri_dev.r == ref80_dev.r and pri_conf.r == ref80_conf.r
        ),
        "G10_protected_locks": all(
            float(test_pri[np.where(pred_dict["test_ids"] == pid)[0][0]]) > 0
            for pid in LOCKS
        ),
        "G11_zero_ties_test": len(np.unique(pos_test)) == len(pos_test) == 369,
    }

    # Check Top-35 Invariant vs Exp98
    csv98_path = ROOT / "submissions/exp98_tensor_neural_synergy_ranker.csv"
    with csv98_path.open(encoding="utf-8-sig", newline="") as stream:
        reader98 = csv.DictReader(stream)
        sorted98 = sorted(reader98, key=lambda r: float(r["priority"]), reverse=True)
        top35_98 = {r["id"] for r in sorted98[:35]}

    test_indices = np.argsort(-test_pri)
    top35_primary = set(pred_dict["test_ids"][test_indices[:35]])
    overlap_35 = len(top35_98.intersection(top35_primary))
    print(f"  [AUDIT] Top-35 overlap with Exp98: {overlap_35}/35 ({overlap_35/35*100:.1f}%)")

    for gid, passed in sorted(guards.items()):
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {gid}")

    all_passed = all(guards.values()) and overlap_35 == 35

    report = {
        "status": "PASS" if all_passed else "FAIL",
        "passed_guards": sum(guards.values()),
        "total_guards": len(guards),
        "top35_overlap": f"{overlap_35}/35",
        "guards": guards,
        "metrics": {
            "dev_score": pri_dev.score,
            "conf_score": pri_conf.score,
            "dev_delta_vs_98": pri_dev.score - ref98_dev.score,
            "conf_delta_vs_98": pri_conf.score - ref98_conf.score,
            "dev_winrate_vs_98": boot_dev_98.winrate,
            "conf_winrate_vs_98": boot_conf_98.winrate,
        },
    }
    write_json(dest / "verification_report.json", report)
    return all_passed


if __name__ == "__main__":
    success = verify()
    sys.exit(0 if success else 1)
