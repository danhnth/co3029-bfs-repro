"""Frozen competition inputs and row-aligned abstract/embedding provenance."""

import json
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

EMBEDDING_NAMES = ("scibert_scivocab_uncased", "all_MiniLM_L6_v2")


@dataclass(frozen=True, slots=True)
class InputPaths:
    data: Path
    cache: Path
    abstracts: Path


@dataclass(frozen=True, slots=True)
class Inputs:
    train: pd.DataFrame
    test: pd.DataFrame
    embeddings: tuple[NDArray[np.float32], NDArray[np.float32]]
    abstracts: NDArray[np.str_]
    abstract_mask: NDArray[np.bool_]
    hashes: dict[str, str]
    shapes: dict[str, list[int]]
    test_abstract_count: int


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_clean_test(path: Path) -> pd.DataFrame:
    clean, started = [], False
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        text = line.strip()
        if not started:
            index = text.find("id,title")
            if index == -1:
                continue
            started, text = True, text[index:]
        if text.endswith("}"):
            text = text[:-1].strip()
        if text.endswith("\\"):
            text = text[:-1].strip()
        if text:
            clean.append(text)
    return pd.read_csv(StringIO("\n".join(clean)))


def load_inputs(paths: InputPaths) -> Inputs:
    train = pd.read_csv(paths.data / "train.csv")
    train.columns = [str(c).strip().rstrip("\\").strip() for c in train.columns]
    label_column = next(c for c in train.columns if c.lower() == "label")
    train["label"] = train[label_column].astype(int)
    train["worth"] = (train["label"] > 1).astype(int)
    train["gain"] = (train["label"] - 1.0) / 4.0
    test = load_clean_test(paths.data / "Test.csv")
    for frame in (train, test):
        frame["venue"] = frame["venue"].fillna("unknown").astype(str).str.lower().str.strip()
        frame["title"] = frame["title"].fillna("").astype(str).str.strip()
        frame["authors"] = frame["authors"].fillna("").astype(str).str.strip()
        frame["year"] = pd.to_numeric(frame["year"], errors="coerce").fillna(2020).astype(int)
        assert frame["id"].is_unique, "Duplicate competition IDs"
    assert len(train) == 2494 and len(test) == 596, "Unexpected competition rows"
    assert train["label"].between(1, 5).all(), "Unexpected rating"
    files = {"train.csv": paths.data / "train.csv", "Test.csv": paths.data / "Test.csv",
             "abstracts_raw.jsonl": paths.abstracts}
    embeddings, shapes = [], {}
    for name in EMBEDDING_NAMES:
        for split, frame in (("train", train), ("test", test)):
            filename = f"{name}_{split}.npy"
            path = paths.cache / filename
            array = np.load(path, allow_pickle=False)
            assert array.ndim == 2 and len(array) == len(frame), filename
            assert np.isfinite(array).all(), filename
            files[filename], shapes[filename] = path, list(array.shape)
            if split == "train":
                embeddings.append(array)
    records = {"train": {}, "test": {}}
    with paths.abstracts.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                split, paper_id = record["split"], int(record["id"])
                abstract = record.get("abstract") or ""
                assert split in records and isinstance(abstract, str), "Invalid abstract record"
                records[split][paper_id] = abstract
    abstracts = np.asarray([records["train"].get(int(i), "") for i in train["id"]])
    test_count = sum(bool(records["test"].get(int(i), "")) for i in test["id"])
    return Inputs(train, test, (embeddings[0], embeddings[1]), abstracts,
                  np.char.str_len(abstracts) > 0,
                  {name: file_hash(path) for name, path in files.items()}, shapes, test_count)
