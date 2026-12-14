"""Immutable dataclasses, array contracts, error hierarchy, and hashing for Exp114."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]
Float32Array: TypeAlias = NDArray[np.float32]
IntArray: TypeAlias = NDArray[np.int64]
Strings: TypeAlias = NDArray[np.str_]
Array: TypeAlias = FloatArray | Float32Array | IntArray | Strings | NDArray[np.bool_]
Json: TypeAlias = dict[str, Any]


class EvidenceError(Exception):
    """Refusal on missing, corrupted, or nonconforming evidence."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceError(message)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        hasher = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path: Path, payload: Json) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temp.replace(path)


@dataclass(frozen=True, slots=True)
class Metric:
    score: float
    q: float
    r: float
    selected: int


@dataclass(frozen=True, slots=True)
class Bootstrap:
    winrate: float
    median_delta: float
    p05: float
    p95: float


@dataclass(frozen=True, slots=True)
class Population:
    ids: Strings
    labels: IntArray
    venues: Strings

    def __post_init__(self) -> None:
        n = len(self.ids)
        require(n > 0 and len(set(self.ids)) == n, "Unique IDs required")
        require(self.labels.shape == (n,) and self.venues.shape == (n,), "Shape mismatch")
        require(bool(np.all((self.labels >= 1) & (self.labels <= 5))), "Labels range 1..5")


@dataclass(frozen=True, slots=True)
class Papers:
    ids: Strings
    titles: tuple[str, ...]
    venues: Strings
    views: tuple[FloatArray, ...]

    def __post_init__(self) -> None:
        n = len(self.ids)
        require(n > 0 and len(set(self.ids)) == n, "Unique paper IDs required")
        require(len(self.titles) == n and self.venues.shape == (n,), "Metadata shape mismatch")
        require(len(self.views) == 6, "Expected 6 embedding views")
        for v in self.views:
            require(v.shape[0] == n, "View row count mismatch")
            require(v.ndim == 2, "2D view matrix required")
            require(bool(np.isfinite(v).all()), "Non-finite view embedding")

    def take(self, indices: IntArray) -> Papers:
        return Papers(
            self.ids[indices],
            tuple(self.titles[i] for i in indices),
            self.venues[indices],
            tuple(view[indices] for view in self.views),
        )

    def neural_matrix(self) -> Float32Array:
        normalized = [
            view / np.linalg.norm(view, axis=1, keepdims=True)
            for view in self.views
        ]
        return np.concatenate(normalized, axis=1).astype(np.float32)

    def dense_matrix_64(self) -> FloatArray:
        normalized = [
            view / np.linalg.norm(view, axis=1, keepdims=True)
            for view in self.views
        ]
        return np.concatenate(normalized, axis=1).astype(np.float64)
