import argparse
import json
from pathlib import Path

import numpy as np
from data import InputPaths, file_hash, load_inputs
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedKFold


def independent_metric(labels: NDArray, priorities: NDArray,
                       ids: NDArray | None) -> dict[str, float | int]:
    selected = np.flatnonzero(priorities > 0)
    permutation = (np.argsort(-priorities[selected], kind="mergesort") if ids is None
                   else np.lexsort((ids[selected].astype(str), -priorities[selected])))
    order = selected[permutation]
    weights = 1.0 / np.log2(np.arange(2, len(order) + 2))
    q = float(np.dot(weights, (labels[order] - 1.0) / 4) / weights.sum()) if len(order) else 0.0
    total = np.count_nonzero(labels > 1)
    r = float(np.count_nonzero(labels[order] > 1) / total) if total else 0.0
    return {"score": 2 * q * r / (q + r) if q + r else 0.0,
            "q": q, "r": r, "selected": len(order)}


def verify(output: Path, paths: InputPaths, source_dir: Path) -> dict:
    reported = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    inputs = load_inputs(paths)
    assert reported["input_hashes"] == inputs.hashes, "Input provenance mismatch"
    for filename, expected_hash in reported["source_hashes"].items():
        assert file_hash(source_dir / filename) == expected_hash, filename
    full = reported["mode"] == "full"
    with np.load(output / "oof_predictions.npz", allow_pickle=False) as archive:
        ids, labels, venues = archive["ids"], archive["labels"], archive["venues"]
        np.testing.assert_array_equal(ids, inputs.train["id"].to_numpy())
        np.testing.assert_array_equal(labels, inputs.train["label"].to_numpy())
        np.testing.assert_array_equal(venues, inputs.train["venue"].to_numpy(dtype=str))
        np.testing.assert_array_equal(archive["abstract_mask"], inputs.abstract_mask)
        expected_nonpaper = inputs.train["title"].str.contains(
            r"proceeding|preface|front matter|table of contents", case=False).to_numpy()
        np.testing.assert_array_equal(archive["nonpaper_mask"], expected_nonpaper)
        seeds = archive["seeds"].tolist()
        assert seeds == ([42, 123, 2026] if full else [42])
        assert reported["completed_folds"] == (15 if full else 1)
        stratification = inputs.train["venue"] + "_" + inputs.train["label"].astype(str)
        for seed_index, seed in enumerate(seeds):
            expected = np.full(len(inputs.train), -1, dtype=int)
            for fold, (_, validation) in enumerate(StratifiedKFold(
                    5, shuffle=True, random_state=seed).split(inputs.train, stratification)):
                expected[validation] = fold
                if not full:
                    break
            np.testing.assert_array_equal(archive["fold_ids"][seed_index], expected)
        covered = np.all(archive["fold_ids"] >= 0, axis=0)
        np.testing.assert_array_equal(archive["covered"], covered)
        if full:
            assert covered.all()
        heads = archive["gain_heads"][:, covered]
        probability = archive["p_branches"][:, covered]
        assert np.isfinite(heads).all() and np.isfinite(probability).all()
        assert ((heads >= 0) & (heads <= 1)).all()
        assert ((probability >= 0) & (probability <= 1)).all()
        weights = np.asarray([0.25, 0.25, 0.50])
        reference = 0.25 * heads[:, :, 0, 0] + 0.25 * heads[:, :, 1, 0] + 0.50 * heads[:, :, 2, 0]
        mixture = 0.50 * heads[..., 0] + 0.25 * heads[..., 1] + 0.25 * heads[..., 2]
        a = 0.25 * mixture[:, :, 0] + 0.25 * mixture[:, :, 1] + 0.50 * mixture[:, :, 2]
        mask = inputs.abstract_mask[covered]
        b = np.where(mask, 0.85 * reference + 0.15 * heads[:, :, 3, 0], reference)
        ab = np.where(mask, 0.85 * a + 0.15 * mixture[:, :, 3], a)
        per_seed_gains = np.stack([reference, a, b, ab], axis=-1)
        gains = per_seed_gains.mean(axis=0)
        pooled_probability = probability.mean(axis=0) @ weights
        selected = (pooled_probability >= 0.42) & ~expected_nonpaper[covered]
        priorities = np.where(selected[:, None], np.maximum(gains, 1e-4), 0)
        np.testing.assert_allclose(archive["pooled_probability"], pooled_probability, atol=1e-14)
        np.testing.assert_allclose(archive["pooled_gains"], gains, atol=1e-14)
        np.testing.assert_allclose(archive["pooled_priorities"], priorities, atol=1e-14)
        assert np.array_equal(gains[~mask, 0], gains[~mask, 2])
        assert np.array_equal(gains[~mask, 1], gains[~mask, 3])
        venue_mask = venues[covered] != "iclp"
        metrics, official_metrics, official_per_seed, tie_counts = {}, {}, {}, {}
        for arm_index, arm in enumerate(("REF", "A", "B", "AB")):
            result = independent_metric(labels[covered][venue_mask],
                                        priorities[venue_mask, arm_index], None)
            for component, actual in result.items():
                np.testing.assert_allclose(actual, reported["pooled_rule"][arm][component],
                                           atol=1e-12, rtol=0, err_msg=f"{arm} {component}")
            metrics[arm] = result
            official_metrics[arm] = independent_metric(labels[covered][venue_mask],
                                                       priorities[venue_mask, arm_index],
                                                       ids[covered][venue_mask])
            positive = priorities[venue_mask, arm_index]
            _, counts = np.unique(positive[positive > 0], return_counts=True)
            tie_counts[arm] = int(counts[counts > 1].sum())
            if not tie_counts[arm]:
                np.testing.assert_allclose(result["score"], official_metrics[arm]["score"], atol=1e-12)
            for seed_index, seed in enumerate(seeds):
                seed_selected = (probability[seed_index] @ weights >= 0.42) & ~expected_nonpaper[covered]
                seed_priority = np.where(seed_selected, np.maximum(per_seed_gains[seed_index, :, arm_index],
                                                                   1e-4), 0)
                seed_result = independent_metric(labels[covered][venue_mask], seed_priority[venue_mask], None)
                for component, actual in seed_result.items():
                    np.testing.assert_allclose(actual, reported["per_seed_rule"][str(seed)][arm][component],
                                               atol=1e-12, rtol=0)
                official_per_seed.setdefault(str(seed), {})[arm] = independent_metric(
                    labels[covered][venue_mask], seed_priority[venue_mask], ids[covered][venue_mask])
        delta = metrics["AB"]["score"] - metrics["REF"]["score"]
        verdict = ("PASS" if delta >= 0.003 else "REJECT") if full else "NON_DECISIVE_SMOKE"
        assert reported["threshold"] == 0.42 and reported["gate"] == 0.003
        assert reported["primary_arm"] == "AB" and reported["verdict"] == verdict
        for arm in ("REF", "A", "B", "AB"):
            np.testing.assert_allclose(reported["deltas"][arm],
                                       metrics[arm]["score"] - metrics["REF"]["score"], atol=1e-12)
    official_delta = official_metrics["AB"]["score"] - official_metrics["REF"]["score"]
    official_verdict = ("PASS" if official_delta >= 0.003 else "REJECT") if full else "NON_DECISIVE_SMOKE"
    result = {"verification": "PASS", "verdict": verdict, "delta_AB": delta,
              "pooled_rule": metrics, "official_pooled_rule": official_metrics,
              "official_delta_AB": official_delta, "official_verdict": official_verdict,
              "official_per_seed_rule": official_per_seed, "pooled_tied_selected_rows": tie_counts,
              "tie_policy": "Primary preserves predeclared legacy row order; official string-ID audit reported separately",
              "verifier_sha256": file_hash(Path(__file__)), "source_directory": str(source_dir)}
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("downloads/assignment-data-mining-261"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache_emb"))
    parser.add_argument("--abstracts", type=Path,
                        default=Path("experiments/17_abstracts/abstracts_raw.jsonl"))
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    verification = verify(args.output, InputPaths(args.data_dir, args.cache_dir, args.abstracts), args.source_dir)
    if args.save:
        (args.output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n",
                                                       encoding="utf-8")
