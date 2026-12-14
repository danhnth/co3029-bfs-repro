import argparse
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from data import InputPaths, Inputs, file_hash, load_inputs
from heads import HeadSettings, fit_abstract_gain, fit_gain, fit_probability
from numpy.typing import NDArray
from reference import FeaturePair, build_features
from scoring import (
    ARM_NAMES,
    BRANCH_WEIGHTS,
    GATE,
    NONPAPER,
    SEEDS,
    THRESHOLD,
    blend_arms,
    make_priorities,
    metric_dict,
    primary_verdict,
    score_arms,
)
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


@dataclass(frozen=True, slots=True)
class RunSettings:
    inputs: InputPaths
    output: Path
    smoke: bool


def run_fold(inputs: Inputs, indices: tuple[NDArray, NDArray], seed: int) -> tuple[NDArray, NDArray]:
    training, validation = indices
    frames = inputs.train.iloc[training], inputs.train.iloc[validation]
    embedding_pairs = tuple(FeaturePair(embedding[training], embedding[validation])
                            for embedding in inputs.embeddings)
    features = build_features(frames, (embedding_pairs[0], embedding_pairs[1]))
    labels = frames[0]["label"].to_numpy()
    probabilities, gain_heads = [], []
    for index, branch in enumerate(features.branches):
        settings = HeadSettings(0.4 if index == 0 else 0.2, seed,
                                np.logspace(0, 2.5, 20) if index == 0
                                else np.logspace(0.5, 3.0, 20))
        probabilities.append(fit_probability(branch, labels, settings))
        gain_heads.append(fit_gain(branch, labels, settings))
    gain_heads.append(fit_abstract_gain(features.metadata,
                                       (inputs.abstracts[training], inputs.abstracts[validation]),
                                       (labels, seed)))
    head_array = np.stack([np.column_stack([head.weighted, head.unweighted, head.ordinal])
                           for head in gain_heads], axis=1)
    return np.column_stack(probabilities), head_array


def gains_from_heads(head_array: NDArray, mask: NDArray) -> NDArray:
    from heads import GainHeads

    heads = tuple(GainHeads(*(head_array[:, branch, head] for head in range(3)))
                  for branch in range(4))
    return blend_arms((heads[0], heads[1], heads[2], heads[3]), mask)


def run(settings: RunSettings) -> dict:
    inputs = load_inputs(settings.inputs)
    settings.output.mkdir(parents=True, exist_ok=True)
    log_path = settings.output / "run.log"
    log_path.write_text("", encoding="utf-8")

    def report(text: str) -> None:
        print(text, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")

    seeds = SEEDS[:1] if settings.smoke else SEEDS
    count = len(inputs.train)
    probability = np.full((len(seeds), count, 3), np.nan)
    heads = np.full((len(seeds), count, 4, 3), np.nan)
    fold_ids = np.full((len(seeds), count), -1, dtype=np.int16)
    labels = inputs.train["label"].to_numpy()
    venue_mask = inputs.train["venue"].to_numpy() != "iclp"
    nonpaper = inputs.train["title"].str.contains(NONPAPER).to_numpy()
    stratification = inputs.train["venue"] + "_" + inputs.train["label"].astype(str)
    report(f"mode={'NON_DECISIVE_SMOKE' if settings.smoke else 'FULL'} seeds={seeds} "
           f"threshold={THRESHOLD} gate=+{GATE} train_abstracts={inputs.abstract_mask.sum()}/{count} "
           f"test_abstracts={inputs.test_abstract_count}/{len(inputs.test)}")
    per_seed, completed_folds = {}, 0
    started = perf_counter()
    for seed_index, seed in enumerate(seeds):
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (training, validation) in enumerate(splitter.split(inputs.train, stratification)):
            assert np.all(fold_ids[seed_index, validation] == -1), "Repeated OOF assignment"
            report(f"seed={seed} fold={fold} fit train={len(training)} validation={len(validation)}")
            with threadpool_limits(limits=2):
                prob, gain = run_fold(inputs, (training, validation), seed)
            assert np.isfinite(prob).all() and np.isfinite(gain).all(), "Nonfinite model outputs"
            probability[seed_index, validation] = prob
            heads[seed_index, validation] = gain
            fold_ids[seed_index, validation] = fold
            completed_folds += 1
            report(f"seed={seed} fold={fold} done elapsed_seconds={perf_counter() - started:.1f}")
            if settings.smoke:
                break
        covered = fold_ids[seed_index] >= 0
        seed_gains = gains_from_heads(heads[seed_index, covered], inputs.abstract_mask[covered])
        seed_probability = probability[seed_index, covered] @ BRANCH_WEIGHTS
        priorities = make_priorities(seed_probability, seed_gains, nonpaper[covered])
        metrics = score_arms(labels[covered], priorities, venue_mask[covered])
        per_seed[str(seed)] = metric_dict(metrics)
        report(f"seed={seed} +rule {json.dumps(per_seed[str(seed)], sort_keys=True)}")
    covered = np.all(fold_ids >= 0, axis=0)
    pooled_probability = probability[:, covered].mean(axis=0) @ BRANCH_WEIGHTS
    per_seed_gains = np.stack([gains_from_heads(seed_heads[covered], inputs.abstract_mask[covered])
                               for seed_heads in heads])
    pooled_gains = per_seed_gains.mean(axis=0)
    priorities = make_priorities(pooled_probability, pooled_gains, nonpaper[covered])
    pooled = score_arms(labels[covered], priorities, venue_mask[covered])
    complete = completed_folds == 15 and np.all(covered) and tuple(seeds) == SEEDS
    assert settings.smoke or complete, "Incomplete full OOF"
    absent = ~inputs.abstract_mask[covered]
    assert np.array_equal(pooled_gains[absent, 0], pooled_gains[absent, 2])
    assert np.array_equal(pooled_gains[absent, 1], pooled_gains[absent, 3])
    assert np.all((priorities > 0) == (priorities[:, :1] > 0))
    deltas = {arm: pooled[arm].score - pooled["REF"].score for arm in ARM_NAMES}
    verdict = primary_verdict(pooled, bool(complete))
    sources = {path.name: file_hash(path) for path in Path(__file__).parent.glob("*.py")}
    metrics = {"schema_version": 1, "mode": "smoke" if settings.smoke else "full",
               "primary_arm": "AB", "verdict": verdict, "threshold": THRESHOLD, "gate": GATE,
               "seeds": list(seeds), "completed_folds": completed_folds,
               "rows_scored": int(covered.sum()), "non_iclp_rows_scored": int(venue_mask[covered].sum()),
               "per_seed_rule": per_seed, "pooled_rule": metric_dict(pooled), "deltas": deltas,
               "input_hashes": inputs.hashes, "source_hashes": sources,
               "embedding_shapes": inputs.shapes,
               "abstract_coverage": {"train": int(inputs.abstract_mask.sum()), "train_rows": count,
                                     "test": inputs.test_abstract_count, "test_rows": len(inputs.test)},
               "historical_provenance_only": {"local_ref_rule": 0.59374, "kaggle_v6_rule": 0.59571},
               "versions": {"python": platform.python_version(), "numpy": np.__version__,
                            "pandas": pd.__version__, "scipy": scipy.__version__,
                            "sklearn": sklearn.__version__},
               "elapsed_seconds": perf_counter() - started,
               "metric_ties": "legacy stable row-order; official string-ID sensitivity checked independently"}
    np.savez_compressed(settings.output / "oof_predictions.npz", ids=inputs.train["id"].to_numpy(),
                        labels=labels, venues=inputs.train["venue"].to_numpy(dtype=str),
                        abstract_mask=inputs.abstract_mask, nonpaper_mask=nonpaper,
                        fold_ids=fold_ids, seeds=np.asarray(seeds), p_branches=probability,
                        gain_heads=heads, covered=covered, pooled_probability=pooled_probability,
                        pooled_gains=pooled_gains, pooled_priorities=priorities)
    (settings.output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
    report(f"POOLED +rule {json.dumps(metrics['pooled_rule'], sort_keys=True)}")
    report(f"PRIMARY AB delta={deltas['AB']:+.8f} gate=+{GATE} verdict={verdict}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("downloads/assignment-data-mining-261"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache_emb"))
    parser.add_argument("--abstracts", type=Path,
                        default=Path("experiments/17_abstracts/abstracts_raw.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("experiments/18_lever_ab/output"))
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    if "--smoke" in sys.argv and arguments.output == Path("experiments/18_lever_ab/output"):
        arguments.output = Path("experiments/18_lever_ab/smoke_output")
    run(RunSettings(InputPaths(arguments.data_dir, arguments.cache_dir, arguments.abstracts),
                    arguments.output, arguments.smoke))


if __name__ == "__main__":
    main()
