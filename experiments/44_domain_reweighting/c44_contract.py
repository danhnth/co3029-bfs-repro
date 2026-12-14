"""Shared experiment data contracts and integrity primitives."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

HERE: Final = Path(__file__).resolve().parent
ROOT: Final = HERE.parents[1]
SEEDS: Final = (42, 123, 2026)
ARMS: Final = ("REF", "DROP_ICLP", "VENUE", "PRIMARY")
SCENARIOS: Final = ("main", "duplicate", "year")
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Json = None | bool | int | float | str | list["Json"] | dict[str, "Json"]


@dataclass(slots=True)  # noqa: MUTABLE_OK - contextlib must assign exception tracebacks.
class EvidenceError(RuntimeError):
    detail: str

    def __str__(self) -> str:
        return self.detail


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise EvidenceError(detail)


@dataclass(frozen=True, slots=True)
class Metadata:
    venues: NDArray[np.str_]
    years: IntArray
    scibert: FloatArray
    minilm: FloatArray

    def take(self, index: IntArray) -> Metadata:
        return Metadata(self.venues[index], self.years[index],
                        self.scibert[index], self.minilm[index])


@dataclass(frozen=True, slots=True)
class Rows:
    ids: NDArray[np.str_]
    labels: IntArray
    venues: NDArray[np.str_]
    nonpaper: NDArray[np.bool_]

    def take(self, index: IntArray) -> Rows:
        return Rows(self.ids[index], self.labels[index], self.venues[index], self.nonpaper[index])


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: Json) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
