"""Generate test candidate for experiment 18 A+B (multi-head + abstract branch).

Uses the exact same recipe as the OOF evaluator:
- Seeds 42, 123, 2026; train on full train for test prediction
- REF trio unchanged (title TF-IDF / SciBERT / MiniLM + meta)
- A+B gain = 0.85 * A_gain + 0.15 * h4 where abstract exists, else A_gain
- Threshold 0.42 fixed; non-paper rule applied
- Test predictions averaged over 3 seeds

Output: experiments/18_lever_ab/v8_ab_th42.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold

from data import InputPaths, Inputs, load_inputs
from heads import GainHeads, HeadSettings, fit_gain, fit_probability, ordinal_gain
from reference import FeaturePair, build_features, title_vectorizer
from scoring import BRANCH_WEIGHTS, NONPAPER, SEEDS, THRESHOLD, blend_arms, make_priorities


def fit_abstract_head_test(
    train_metadata: csr_matrix,
    test_metadata: csr_matrix,
    train_abstracts: NDArray,
    test_abstracts: NDArray,
    labels: NDArray,
    seed: int,
) -> GainHeads:
    train_mask = np.char.str_len(train_abstracts) > 0
    test_mask = np.char.str_len(test_abstracts) > 0
    vectorizer = title_vectorizer()
    train_text = vectorizer.fit_transform(train_abstracts[train_mask])
    test_text = vectorizer.transform(test_abstracts[test_mask])
    pair = FeaturePair(
        hstack([train_text, train_metadata[train_mask]]).tocsr(),
        hstack([test_text, test_metadata[test_mask]]).tocsr(),
    )
    predictions = fit_gain(pair, labels[train_mask], HeadSettings(0.4, seed, np.logspace(0, 2.5, 20)))
    columns = []
    for values in (predictions.weighted, predictions.unweighted, predictions.ordinal):
        column = np.zeros(len(test_abstracts))
        column[test_mask] = values
        columns.append(column)
    return GainHeads(*columns)


def run_seed_test(
    inputs: Inputs,
    test_embeddings: tuple[NDArray, NDArray],
    seed: int,
    abstracts_path: Path,
) -> tuple[NDArray, NDArray]:
    train_df = inputs.train
    test_df = inputs.test
    embedding_pairs = (
        FeaturePair(inputs.embeddings[0], test_embeddings[0]),
        FeaturePair(inputs.embeddings[1], test_embeddings[1]),
    )
    features = build_features((train_df, test_df), embedding_pairs)
    labels = train_df["label"].to_numpy()

    probabilities, gain_heads = [], []
    for index, branch in enumerate(features.branches):
        settings = HeadSettings(
            0.4 if index == 0 else 0.2,
            seed,
            np.logspace(0, 2.5, 20) if index == 0 else np.logspace(0.5, 3.0, 20),
        )
        probabilities.append(fit_probability(branch, labels, settings))
        gain_heads.append(fit_gain(branch, labels, settings))

    test_abstracts_dict = {}
    with open(abstracts_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                if record["split"] == "test":
                    test_abstracts_dict[int(record["id"])] = record.get("abstract") or ""
    test_abstracts = np.asarray([test_abstracts_dict.get(int(i), "") for i in inputs.test["id"]])

    gain_heads.append(
        fit_abstract_head_test(
            features.metadata.train,
            features.metadata.validation,
            inputs.abstracts,
            test_abstracts,
            labels,
            seed,
        )
    )

    head_array = np.stack(
        [np.column_stack([head.weighted, head.unweighted, head.ordinal]) for head in gain_heads],
        axis=1,
    )
    gains = blend_arms(
        (
            GainHeads(head_array[:, 0, 0], head_array[:, 0, 1], head_array[:, 0, 2]),
            GainHeads(head_array[:, 1, 0], head_array[:, 1, 1], head_array[:, 1, 2]),
            GainHeads(head_array[:, 2, 0], head_array[:, 2, 1], head_array[:, 2, 2]),
            GainHeads(head_array[:, 3, 0], head_array[:, 3, 1], head_array[:, 3, 2]),
        ),
        np.ones(len(test_df), dtype=bool),
    )
    return np.column_stack(probabilities), gains


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", type=Path, default=Path("downloads/assignment-data-mining-261")
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("cache_emb"))
    parser.add_argument(
        "--abstracts", type=Path, default=Path("experiments/17_abstracts/abstracts_raw.jsonl")
    )
    parser.add_argument("--output", type=Path, default=Path("experiments/18_lever_ab/v8_ab_th42.csv"))
    args = parser.parse_args()

    inputs = load_inputs(InputPaths(args.data_dir, args.cache_dir, args.abstracts))
    test_embeddings = (
        np.load(args.cache_dir / "scibert_scivocab_uncased_test.npy"),
        np.load(args.cache_dir / "all_MiniLM_L6_v2_test.npy"),
    )

    te_prob_sum = np.zeros((len(inputs.test), 3))
    te_gain_sum = np.zeros((len(inputs.test), 4))

    for seed in SEEDS:
        prob, gains = run_seed_test(inputs, test_embeddings, seed, args.abstracts)
        te_prob_sum += prob
        te_gain_sum += gains
        print(f"seed={seed} test prediction done", flush=True)

    te_prob = te_prob_sum / len(SEEDS)
    te_gains = te_gain_sum / len(SEEDS)

    p_fused = te_prob @ BRANCH_WEIGHTS
    nonpaper_mask = inputs.test["title"].str.contains(NONPAPER).to_numpy()
    all_priorities = make_priorities(p_fused, te_gains, nonpaper_mask)
    priorities = all_priorities[:, 3]

    out = pd.DataFrame({"id": inputs.test["id"].values, "priority": np.round(priorities, 6)})
    assert list(out.columns) == ["id", "priority"]
    assert len(out) == 596
    assert (out["priority"] >= 0).all()
    assert out["id"].tolist() == inputs.test["id"].tolist()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    selected = int((out["priority"] > 0).sum())
    print(f"SAVED {args.output} rows=596 selected={selected}/596")


if __name__ == "__main__":
    main()
