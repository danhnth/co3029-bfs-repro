"""Validated per-arm/fold prediction checkpoints bound to one immutable run."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from c44_contract import ARMS, SCENARIOS, SEEDS, FloatArray, IntArray, require
from c44_model import Fold
from c44_store import Archive, atomic_archive, read_archive
from c44_weights import Weights


@dataclass(frozen=True, slots=True)
class RunIdentity:
    run_id: str
    fingerprint: str


@dataclass(frozen=True, slots=True)
class BundleKey:
    scenario: str
    seed_index: int
    fold: int
    arm_index: int

    def __post_init__(self) -> None:
        require(self.scenario in SCENARIOS and 0 <= self.seed_index < 3
                and 0 <= self.fold < 5 and 0 <= self.arm_index < 4, "Invalid checkpoint key")

    @property
    def filename(self) -> str:
        return f"{self.scenario}_{SEEDS[self.seed_index]}_{self.fold}_{ARMS[self.arm_index]}.npz"


@dataclass(frozen=True, slots=True)
class BundleSpec:
    identity: RunIdentity
    key: BundleKey
    ids: np.ndarray
    fold: Fold
    weighted: tuple[IntArray, Weights]

    def metadata(self) -> Archive:
        training, audit = self.weighted
        return Archive({"run_id": np.asarray(self.identity.run_id),
            "identity": np.asarray(self.identity.fingerprint), "scenario": np.asarray(self.key.scenario),
            "seed": np.asarray(SEEDS[self.key.seed_index]), "fold": np.asarray(self.key.fold),
            "arm": np.asarray(ARMS[self.key.arm_index]), "training": training,
            "validation": self.fold.validation, "training_ids": self.ids[training],
            "validation_ids": self.ids[self.fold.validation], "weights": audit.values,
            "ess": np.asarray(audit.ess), "eligible": np.asarray(audit.eligible)})


def validate_bundle(archive: Archive, spec: BundleSpec) -> tuple[FloatArray, FloatArray]:
    expected = spec.metadata().arrays
    require(set(archive.arrays) == set(expected) | {"p", "g"}, "Checkpoint schema mismatch")
    for key, array in expected.items():
        saved = archive.arrays[key]
        require(saved.dtype == array.dtype and np.array_equal(saved, array), f"Checkpoint {key} mismatch")
    for key in ("p", "g"):
        array = archive.arrays[key]
        require(array.dtype == np.float64 and array.shape == (len(spec.fold.validation), 3)
                and bool(np.isfinite(array).all() and (array >= 0).all() and (array <= 1).all()),
                f"Checkpoint {key} prediction contract")
    return archive.arrays["p"], archive.arrays["g"]


def load_bundle(output: Path, spec: BundleSpec) -> tuple[FloatArray, FloatArray] | None:
    path = output / "checkpoints" / spec.key.filename
    return validate_bundle(read_archive(path), spec) if path.exists() else None


def save_bundle(output: Path, spec: BundleSpec, predictions: tuple[FloatArray, FloatArray]) -> None:
    arrays = {**spec.metadata().arrays, "p": predictions[0], "g": predictions[1]}
    archive = Archive(arrays)
    validate_bundle(archive, spec)
    atomic_archive(output / "checkpoints" / spec.key.filename, archive)
