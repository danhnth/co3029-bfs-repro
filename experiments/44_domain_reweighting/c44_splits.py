"""Label-free duplicate/year stress construction and original V6 main folds."""
from __future__ import annotations

import hashlib
import re

import numpy as np
from c44_contract import SEEDS, IntArray
from c44_inputs import Dataset
from sklearn.model_selection import StratifiedKFold


def duplicate_groups(titles: list[str], dois: list[str]) -> IntArray:
    """Deterministic union-find with exact DOI/title and trigram near duplicates."""
    parent = np.arange(len(titles), dtype=np.int64)

    def root(index: int) -> int:
        while parent[index] != index:
            index = int(parent[index])
        return index

    normalized = [" ".join(re.findall(r"[a-z0-9]+", title.lower())) for title in titles]
    doi = [text.strip().lower().removeprefix("https://doi.org/") for text in dois]
    grams = [{text[j:j+3] for j in range(len(text)-2)} for text in normalized]
    for i in range(len(titles)):
        for j in range(i):
            exact = bool(doi[i] and doi[i] == doi[j]) or bool(
                normalized[i] and normalized[i] == normalized[j])
            near = (len(normalized[i]) >= 12 and len(normalized[j]) >= 12
                    and len(grams[i] & grams[j]) >= .85 * len(grams[i] | grams[j]))
            if exact or near:
                a, b = root(i), root(j)
                parent[max(a, b)] = min(a, b)
    return np.asarray([root(i) for i in range(len(titles))], dtype=np.int64)


def group_folds(groups: IntArray, ids: np.ndarray) -> IntArray:
    members = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    result = np.empty((3, len(groups)), dtype=np.int64)
    for seed_index, seed in enumerate(SEEDS):
        ordered = sorted(members, key=lambda index: (
            -len(index), hashlib.sha256(f"{seed}:{min(ids[index])}".encode()).hexdigest()))
        counts = np.zeros(5, dtype=np.int64)
        for index in ordered:
            fold = int(np.argmin(counts))
            result[seed_index, index] = fold
            counts[fold] += len(index)
    return result


def year_folds(years: IntArray) -> IntArray:
    result = np.empty(len(years), dtype=np.int64)
    for fold, block in enumerate(np.array_split(np.unique(years), 5)):
        result[np.isin(years, block)] = fold
    return np.tile(result, (3, 1))


def build_splits(data: Dataset) -> tuple[dict[str, IntArray], IntArray]:
    rows = data.rows
    main = np.empty((3, len(rows.ids)), dtype=np.int64)
    strata = np.char.add(np.char.add(rows.venues, "_"), rows.labels.astype(str))
    for seed_index, seed in enumerate(SEEDS):
        for fold, (_, valid) in enumerate(StratifiedKFold(
                5, shuffle=True, random_state=seed).split(rows.ids, strata)):
            main[seed_index, valid] = fold
    groups = duplicate_groups(data.frame["title"].tolist(), data.frame["doi"].tolist())
    return {"main": main, "duplicate": group_folds(groups, rows.ids),
            "year": year_folds(data.metadata.years)}, groups
