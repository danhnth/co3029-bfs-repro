"""Frozen competition inputs, fold partitions, and reference priority vectors for Exp114."""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

ROOT: Final = Path(__file__).resolve().parents[2]
for directory in ("44_domain_reweighting", "18_lever_ab"):
    sys.path.insert(0, str(ROOT / "experiments" / directory))

from c114_artifacts import (
    Array,
    FloatArray,
    IntArray,
    Papers,
    Strings,
    digest,
    require,
)

SEEDS: Final = (42, 123, 2026, 7, 99, 2027)
VIEW_NAMES: Final = (
    "scibert_scivocab_uncased",
    "all_MiniLM_L6_v2",
    "specter",
    "specter2",
    "mpnet",
    "bge_large",
)
WIDTHS: Final = (768, 384, 768, 768, 768, 1024)
LOCKS: Final = ("1281", "1082", "1083", "1185", "1207", "1305", "1343", "1393")


@dataclass(frozen=True, slots=True)
class Fold:
    seed: int
    fold: int
    training: IntArray
    validation: IntArray
    path: Path


@dataclass(frozen=True, slots=True)
class Inputs:
    train: Papers
    test: Papers
    labels: IntArray
    folds: tuple[Fold, ...]
    evaluation: IntArray
    references: dict[str, Array]
    hashes: dict[str, str]


def check_ids(actual: Strings, expected: Strings) -> None:
    require(
        actual.ndim == 1
        and len(set(actual)) == len(actual)
        and np.array_equal(actual, expected),
        "ID order/universe mismatch",
    )


def check_fold(fold: Fold, ids: Strings, heldout_ids: Strings) -> None:
    require(fold.seed in SEEDS and 0 <= fold.fold < 5, "Invalid seed/fold")
    for index in (fold.training, fold.validation):
        require(
            index.ndim == 1
            and index.dtype.kind in "iu"
            and len(index) > 0
            and bool(np.all((index >= 0) & (index < len(ids))))
            and len(np.unique(index)) == len(index),
            "Invalid fold indices",
        )
    require(
        not np.intersect1d(fold.training, fold.validation).size
        and len(fold.training) + len(fold.validation) == len(ids),
        "Fold partition mismatch",
    )
    check_ids(heldout_ids, ids[fold.validation])


def joined_column(path: Path, ids: Strings, column: str) -> FloatArray:
    records: dict[str, float] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require({"id", column}.issubset(reader.fieldnames or ()), "CSV schema mismatch")
        for row in reader:
            pid, raw = row["id"].strip(), row[column].strip()
            require(bool(pid) and pid not in records, "Duplicate/blank CSV ID")
            records[pid] = float(raw) if raw else 0.0
    require(set(records) == set(ids), "CSV ID universe mismatch")
    result = np.asarray([records[pid] for pid in ids], dtype=np.float64)
    require(bool(np.all(np.isfinite(result) & (result >= 0))), "Invalid CSV values")
    return result


def citations(path: Path, papers: Papers) -> FloatArray:
    result = joined_column(path, papers.ids, "unified_citation_count")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        venues = {
            row["id"].strip(): row["venue"].strip().lower()
            for row in csv.DictReader(stream)
        }
    require(
        all(
            venues[pid] == venue
            for pid, venue in zip(papers.ids, papers.venues, strict=True)
        ),
        "Metadata venue mismatch",
    )
    return result


def safe_velocity(path: Path, papers: Papers) -> FloatArray:
    cites = joined_column(path, papers.ids, "unified_citation_count")
    years = joined_column(path, papers.ids, "year")
    safe_age = np.maximum(2026.5 - years, 0.5)
    result = np.log1p(cites) / np.log1p(safe_age)
    require(bool(np.all(np.isfinite(result) & (result >= 0))), "Invalid velocity values")
    return result


def load_inputs() -> Inputs:
    from c44_inputs import load
    from data import load_clean_test

    data = load()
    test_frame = load_clean_test(ROOT / "downloads/assignment-data-mining-261/Test.csv")
    test_ids = np.asarray(test_frame["id"].astype(str), dtype=np.str_)
    test_titles = tuple(str(title) for title in test_frame["title"].fillna(""))
    test_venues = np.asarray(
        [str(v).strip().lower() for v in test_frame["venue"].fillna("")]
    )
    paths = [
        ROOT / f"downloads/assignment-data-mining-261/{name}"
        for name in ("train.csv", "Test.csv")
    ]
    views: list[tuple[FloatArray, ...]] = []
    for split, count in (("train", 2494), ("test", 596)):
        matrices: list[FloatArray] = []
        for name, width in zip(VIEW_NAMES, WIDTHS, strict=True):
            path = ROOT / f"cache_emb/{name}_{split}.npy"
            matrix = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
            require(matrix.shape == (count, width), "Embedding shape mismatch")
            matrices.append(matrix)
            paths.append(path)
        views.append(tuple(matrices))

    train = Papers(
        data.rows.ids,
        tuple(str(t) for t in data.frame["title"]),
        data.rows.venues,
        views[0],
    )
    test = Papers(test_ids, test_titles, test_venues, views[1])
    require(len(train.ids) == 2494 and len(test.ids) == 596, "Population mismatch")
    require(not np.intersect1d(train.ids, test.ids).size, "Train/test IDs overlap")
    evaluation = np.flatnonzero(train.venues != "iclp").astype(np.int64)
    require(len(evaluation) == 2038, "Evaluation population mismatch")

    folds: list[Fold] = []
    for seed in SEEDS:
        directory = (
            "55_title_facet_parsing"
            if seed in SEEDS[:3]
            else "55c_outofseed_confirmation"
        )
        coverage = np.zeros(len(train.ids), dtype=np.int64)
        for number in range(5):
            path = ROOT / f"experiments/{directory}/seed{seed}_fold{number}.npz"
            with np.load(path, allow_pickle=False) as archive:
                fold = Fold(
                    seed, number, archive["training"], archive["validation"], path
                )
                check_fold(fold, train.ids, archive["ids"].astype(str))
                coverage[fold.validation] += 1
            paths.append(path)
            folds.append(fold)
        require(bool(np.all(coverage == 1)), "Per-seed validation coverage mismatch")

    base_path = ROOT / "experiments/80_tensor_product_kernel/oof_predictions.npz"
    ref_path = ROOT / "experiments/98_tensor_neural_synergy_ranker/oof_predictions.npz"
    pred112_path = ROOT / "experiments/112_direct_metric_synergy/training_run/predictions.npz"
    csv80_path = ROOT / "submissions/exp80_tensor_product_kernel_ranker.csv"
    csv98_path = ROOT / "submissions/exp98_tensor_neural_synergy_ranker.csv"
    paths.extend((base_path, ref_path, pred112_path, csv80_path, csv98_path))

    references: dict[str, Array] = {}
    with (
        np.load(base_path, allow_pickle=False) as base,
        np.load(ref_path, allow_pickle=False) as ref,
        np.load(pred112_path, allow_pickle=False) as p112,
    ):
        check_ids(base["non_iclp_ids"].astype(str), train.ids[evaluation])
        for split, count in (("dev", 1298), ("conf", 1301)):
            values = np.asarray(
                base[f"priorities_tensor_product_{split}"], dtype=np.float64
            )
            old98 = np.asarray(ref[f"priorities_98_{split}"], dtype=np.float64)
            neural = np.asarray(p112[f"neural_{split}"], dtype=np.float64)
            require(
                values.shape == old98.shape == neural.shape == (2038,)
                and bool(np.isfinite(values).all())
                and bool(np.isfinite(old98).all())
                and bool(np.isfinite(neural).all())
                and bool(np.all(values >= 0))
                and bool(np.all(old98 >= 0)),
                "Reference vector mismatch",
            )
            mask = values > 0
            require(int(mask.sum()) == count, "Reference mask count mismatch")
            require(np.array_equal(mask, old98 > 0), "Reference mask disagreement")
            references[f"base80_{split}"] = values
            references[f"reference98_{split}"] = old98
            references[f"neural_{split}"] = neural
            references[f"mask_{split}"] = mask

        neural_test = np.asarray(p112["neural_test"], dtype=np.float64)
        require(
            neural_test.shape == (596,) and bool(np.isfinite(neural_test).all()),
            "Neural test mismatch",
        )
        references["neural_test"] = neural_test

    with csv80_path.open(encoding="utf-8-sig", newline="") as stream:
        records80 = dict(csv.reader(stream))
        values80_test = np.asarray([float(records80[pid]) for pid in test.ids], dtype=np.float64)
        mask_test = values80_test > 0
        require(int(mask_test.sum()) == 369, "Exp80 test mask count mismatch")
        require(all(records80[pid] > "0" for pid in LOCKS), "Exp80 lock violation")
        references["base80_test"] = values80_test
        references["mask_test"] = mask_test

    with csv98_path.open(encoding="utf-8-sig", newline="") as stream:
        reader98 = csv.DictReader(stream)
        records98 = {row["id"].strip(): float(row["priority"].strip()) for row in reader98}
        values98_test = np.asarray([records98[pid] for pid in test.ids], dtype=np.float64)
        require(int((values98_test > 0).sum()) == 369, "Exp98 test mask count mismatch")
        require(all(records98[pid] > 0 for pid in LOCKS), "Exp98 lock violation")
        references["reference98_test"] = values98_test

    meta_paths = [ROOT / f"cache_metadata/metadata_{name}.csv" for name in ("train", "test")]
    paths.extend(meta_paths)
    references["venues_eval"] = train.venues[evaluation]
    references["venues_test"] = test.venues
    references["citation_raw_eval"] = citations(meta_paths[0], train)[evaluation]
    references["citation_raw_test"] = citations(meta_paths[1], test)
    references["velocity_raw_eval"] = safe_velocity(meta_paths[0], train)[evaluation]
    references["velocity_raw_test"] = safe_velocity(meta_paths[1], test)

    # Compute Top-35 Nearest Neighbor Affinity in SciBERT + SPECTER dual space
    v_sci_eval = train.views[0][evaluation]
    v_sp_eval = train.views[2][evaluation]
    v_sci_eval_norm = v_sci_eval / np.linalg.norm(v_sci_eval, axis=1, keepdims=True)
    v_sp_eval_norm = v_sp_eval / np.linalg.norm(v_sp_eval, axis=1, keepdims=True)

    v_sci_te = test.views[0]
    v_sp_te = test.views[2]
    v_sci_te_norm = v_sci_te / np.linalg.norm(v_sci_te, axis=1, keepdims=True)
    v_sp_te_norm = v_sp_te / np.linalg.norm(v_sp_te, axis=1, keepdims=True)

    for split in ("dev", "conf"):
        pri98 = references[f"reference98_{split}"]
        mask = references[f"mask_{split}"]
        sel_idx = np.flatnonzero(mask)
        order98 = sel_idx[np.argsort(-pri98[sel_idx])]
        top35 = order98[:35]

        sim_sci = (v_sci_eval_norm @ v_sci_eval_norm[top35].T).max(axis=1)
        sim_sp = (v_sp_eval_norm @ v_sp_eval_norm[top35].T).max(axis=1)
        references[f"sim_top35_{split}"] = 0.5 * sim_sci + 0.5 * sim_sp

    mask_te = references["mask_test"]
    sel_te = np.flatnonzero(mask_te)
    pri98_te = references["reference98_test"]
    order98_te = sel_te[np.argsort(-pri98_te[sel_te])]
    top35_te = order98_te[:35]

    sim_sci_te = (v_sci_te_norm @ v_sci_te_norm[top35_te].T).max(axis=1)
    sim_sp_te = (v_sp_te_norm @ v_sp_te_norm[top35_te].T).max(axis=1)
    references["sim_top35_test"] = 0.5 * sim_sci_te + 0.5 * sim_sp_te

    hashes = {str(path.relative_to(ROOT)).replace("\\", "/"): digest(path) for path in paths}
    return Inputs(train, test, data.rows.labels, tuple(folds), evaluation, references, hashes)
