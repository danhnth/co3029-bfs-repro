import argparse
import runpy
from pathlib import Path

import numpy as np
from data import InputPaths, load_inputs
from heads import GainHeads, ordinal_gain
from scoring import (
    Metric,
    blend_arms,
    make_priorities,
    primary_verdict,
    score_arms,
)
from threadpoolctl import threadpool_limits
from verify_results import independent_metric


def check_contracts() -> None:
    values = np.asarray([0.2, 0.4, 0.6])
    heads = tuple(GainHeads(values * k, values * 0.5 * k, values * 0.25 * k)
                  for k in (1.0, 0.9, 0.8, 0.7))
    mask = np.asarray([False, True, True])
    actual = blend_arms((heads[0], heads[1], heads[2], heads[3]), mask)
    expected_ref = values * (0.25 + 0.25 * 0.9 + 0.50 * 0.8)
    expected_a = expected_ref * (0.50 + 0.25 * 0.5 + 0.25 * 0.25)
    np.testing.assert_allclose(actual[:, 0], expected_ref, atol=1e-15)
    np.testing.assert_allclose(actual[:, 1], expected_a, atol=1e-15)
    np.testing.assert_allclose(actual[1:, 2], 0.85 * expected_ref[1:] + 0.15 * values[1:] * 0.7)
    np.testing.assert_allclose(actual[1:, 3],
                               0.85 * expected_a[1:] + 0.15 * values[1:] * 0.7 * 0.6875)
    assert actual[0, 0] == actual[0, 2] and actual[0, 1] == actual[0, 3]
    np.testing.assert_allclose(ordinal_gain(np.asarray([[0.8, 0.9, 0.4, 0.6]])), [0.6])
    priorities = make_priorities(np.asarray([0.4199, 0.42, 0.99]), actual,
                                 np.asarray([False, False, True]))
    assert np.all(priorities[0] == 0) and np.all(priorities[1] > 0)
    assert np.all(priorities[2] == 0)
    metrics = score_arms(np.asarray([1, 5, 1]), priorities, np.asarray([False, True, False]))
    assert all(metric.score == 1.0 and metric.r == 1.0 for metric in metrics.values())
    assert primary_verdict({"REF": Metric(0.6, 0, 0, 0),
                            "AB": Metric(0.602, 0, 0, 0)}, True) == "REJECT"
    assert primary_verdict({"REF": Metric(0.4, 0, 0, 0),
                            "AB": Metric(0.404, 0, 0, 0)}, True) == "PASS"
    assert primary_verdict({"REF": Metric(0.4, 0, 0, 0),
                            "AB": Metric(0.9, 0, 0, 0)}, False) == "NON_DECISIVE_SMOKE"
    tied_labels, tied_priorities = np.asarray([5, 1]), np.asarray([0.5, 0.5])
    legacy_tie = independent_metric(tied_labels, tied_priorities, None)
    official_tie = independent_metric(tied_labels, tied_priorities, np.asarray(["2", "1"]))
    second_weight = 1 / np.log2(3)
    np.testing.assert_allclose(legacy_tie["q"], 1 / (1 + second_weight), atol=1e-15)
    np.testing.assert_allclose(official_tie["q"], second_weight / (1 + second_weight), atol=1e-15)
    assert legacy_tie["score"] != official_tie["score"]
    print("PASS: fixed blends, ordinal projection, missing-abstract behavior, selection, metric and gate")


def check_legacy_parity(output: Path) -> None:
    source = Path("experiments/17_abstracts/evaluate_abstracts.py")
    legacy = runpy.run_path(str(source))
    inputs = load_inputs(InputPaths(Path("downloads/assignment-data-mining-261"), Path("cache_emb"),
                                   Path("experiments/17_abstracts/abstracts_raw.jsonl")))
    with np.load(output / "oof_predictions.npz", allow_pickle=False) as archive:
        folds = archive["fold_ids"][0]
        validation = np.flatnonzero(folds == 0)
        training = np.flatnonzero(folds != 0)
        assert len(validation) > 0
        with threadpool_limits(limits=2):
            original = legacy["run_branch_trio"](
                inputs.train.iloc[training], inputs.train.iloc[validation],
                inputs.embeddings[0][training], inputs.embeddings[0][validation],
                inputs.embeddings[1][training], inputs.embeddings[1][validation], 42)
        for branch in range(3):
            np.testing.assert_allclose(archive["p_branches"][0, validation, branch],
                                       original[2 * branch], atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(archive["gain_heads"][0, validation, branch, 0],
                                       original[2 * branch + 1], atol=1e-12, rtol=1e-12)
    print("PASS: all three REF probability/gain branches match experiment 17 on the real seed-42 fold-0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-smoke", type=Path)
    arguments = parser.parse_args()
    check_contracts()
    if arguments.reference_smoke is not None:
        check_legacy_parity(arguments.reference_smoke)
