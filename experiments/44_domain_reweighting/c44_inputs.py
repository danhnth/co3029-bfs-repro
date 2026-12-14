"""Read original training rows; retain pandas only at the frozen feature API."""
from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd  # noqa: PANDAS_OK - frozen reference DataFrame API only.
from c44_contract import HERE, ROOT, Metadata, Rows, digest, require

sys.dont_write_bytecode = True
FROZEN: Final = ROOT / "experiments/18_lever_ab"
sys.path.insert(0, str(FROZEN))
import reference

require(Path(reference.__file__).resolve() == FROZEN / "reference.py", "reference import collision")
PATTERN: Final = re.compile(r"proceeding|preface|front\s*matters?|table of contents", re.IGNORECASE)
COLUMNS: Final = ("id", "title", "authors", "venue", "year", "doi")


@dataclass(frozen=True, slots=True)
class Dataset:
    frame: pd.DataFrame
    rows: Rows
    metadata: Metadata


def load() -> Dataset:
    """No test file or archived prediction is loaded by this experiment."""
    with (ROOT / "downloads/assignment-data-mining-261/train.csv").open(
            encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        records = [{key.strip().rstrip("\\").strip().lower(): value for key, value in row.items()}
                   for row in reader]
    for row in records:
        for key in ("title", "authors", "doi"):
            row[key] = (row.get(key) or "").strip()
        row["venue"] = (row.get("venue") or "unknown").strip().lower()
        row["year"] = str(int(float(row["year"]))) if row.get("year") else "2020"
    labels = np.asarray([int(row["label"]) for row in records], dtype=np.int64)
    ids = np.asarray([row["id"] for row in records])
    venues = np.asarray([row["venue"] for row in records])
    years = np.asarray([int(row["year"]) for row in records], dtype=np.int64)
    require(len(records) == 2494 and len(set(ids)) == 2494, "Training row/id contract")
    require(bool(np.all((labels >= 1) & (labels <= 5))), "Rating contract")
    embeddings = [np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
                  for path in input_paths()[1:]]
    for matrix, width in zip(embeddings, (768, 384), strict=True):
        require(matrix.shape == (2494, width) and bool(np.isfinite(matrix).all()), "Cache contract")
    frame = pd.DataFrame([{key: row[key] for key in COLUMNS} for row in records])
    frame["year"] = years
    frame["label"], frame["worth"], frame["gain"] = labels, labels > 1, (labels - 1) / 4
    nonpaper = np.asarray([bool(PATTERN.search(row["title"])) for row in records])
    require(int(nonpaper.sum()) == 63, "Frozen nonpaper rule drift")
    return Dataset(frame, Rows(ids, labels, venues, nonpaper),
                   Metadata(venues, years, embeddings[0], embeddings[1]))


def input_paths() -> tuple[Path, ...]:
    return (ROOT / "downloads/assignment-data-mining-261/train.csv",
            ROOT / "cache_emb/scibert_scivocab_uncased_train.npy",
            ROOT / "cache_emb/all_MiniLM_L6_v2_train.npy")


def identity() -> dict[str, str]:
    paths = (*input_paths(), FROZEN / "reference.py", HERE / "PROTOCOL.md",
             *sorted(HERE.glob("*.py")))
    return {str(path.relative_to(ROOT)).replace("\\", "/"): digest(path) for path in paths}
