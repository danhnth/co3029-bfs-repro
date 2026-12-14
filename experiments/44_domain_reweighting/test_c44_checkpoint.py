from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from c44_checkpoint import BundleKey, BundleSpec, RunIdentity, load_bundle, save_bundle
from c44_contract import HERE, EvidenceError, digest
from c44_model import Fold
from c44_store import Archive, atomic_archive, atomic_json, read_archive, run_lock
from c44_weights import Weights


@pytest.fixture
def spec() -> BundleSpec:
    return BundleSpec(RunIdentity("a"*32, "b"*64), BundleKey("main", 0, 0, 0),
        np.arange(12).astype(str), Fold(np.arange(2, 12), np.arange(2), 42),
        (np.arange(2, 12), Weights(np.ones(10), 10., 10)))


def test_checkpoint_restores_exact_predictions_and_weights_when_process_restarts(tmp_path: Path, spec: BundleSpec) -> None:
    # Given
    (tmp_path / "checkpoints").mkdir()
    predictions = (np.full((2, 3), .7), np.full((2, 3), .4))
    save_bundle(tmp_path, spec, predictions)
    # When
    result = load_bundle(tmp_path, replace(spec))
    # Then
    assert result is not None
    np.testing.assert_array_equal(result[0], predictions[0])
    np.testing.assert_array_equal(result[1], predictions[1])
    saved = read_archive(tmp_path / "checkpoints" / spec.key.filename)
    np.testing.assert_array_equal(saved.arrays["weights"], np.ones(10))


def test_partial_is_ignored_when_writer_dies_before_atomic_publication(tmp_path: Path, spec: BundleSpec) -> None:
    # Given
    (tmp_path / "checkpoints").mkdir()
    target = tmp_path / "checkpoints" / spec.key.filename
    script = ("import os,sys; from pathlib import Path; import numpy as np; "
              "from c44_store import Archive,atomic_archive; "
              "os.link=lambda *args: os._exit(19); "
              "atomic_archive(Path(sys.argv[1]),Archive({'p':np.ones((2,3))}))")
    process = subprocess.run([sys.executable, "-B", "-c", script, str(target)], cwd=HERE, check=False)
    assert process.returncode == 19
    # When
    result = load_bundle(tmp_path, spec)
    save_bundle(tmp_path, spec, (np.full((2, 3), .7), np.full((2, 3), .4)))
    # Then
    assert result is None and len(list(target.parent.glob("*.partial"))) == 1
    assert load_bundle(tmp_path, spec) is not None
    assert not (tmp_path / "completed.json").exists()


@pytest.mark.parametrize("field", ["run_id", "identity", "fold", "arm", "validation_ids", "weights", "p", "g"])
def test_checkpoint_rejects_stale_or_invalid_payload_when_checksum_is_valid(
    tmp_path: Path, spec: BundleSpec, field: str,
) -> None:
    # Given
    (tmp_path / "checkpoints").mkdir()
    arrays = {**spec.metadata().arrays, "p": np.full((2, 3), .7), "g": np.full((2, 3), .4)}
    mutations = {"run_id": np.asarray("other"), "identity": np.asarray("other"), "fold": np.asarray(1),
        "arm": np.asarray("PRIMARY"), "validation_ids": np.asarray(["1", "0"]), "weights": np.ones(9),
        "p": np.ones((2, 2)), "g": np.full((2, 3), np.nan)}
    arrays[field] = mutations[field]
    atomic_archive(tmp_path / "checkpoints" / spec.key.filename, Archive(arrays))
    # When / Then
    with pytest.raises(EvidenceError):
        load_bundle(tmp_path, spec)


def test_corruption_is_not_retrained_when_published_bytes_change(tmp_path: Path, spec: BundleSpec) -> None:
    # Given
    (tmp_path / "checkpoints").mkdir()
    save_bundle(tmp_path, spec, (np.full((2, 3), .7), np.full((2, 3), .4)))
    path = tmp_path / "checkpoints" / spec.key.filename
    with path.open("ab") as stream:
        stream.write(b"corruption")
    # When / Then
    with pytest.raises(EvidenceError):
        load_bundle(tmp_path, spec)


def test_existing_checkpoint_is_immutable_when_second_writer_publishes(tmp_path: Path, spec: BundleSpec) -> None:
    # Given
    (tmp_path / "checkpoints").mkdir()
    predictions = (np.full((2, 3), .7), np.full((2, 3), .4))
    save_bundle(tmp_path, spec, predictions)
    path = tmp_path / "checkpoints" / spec.key.filename
    original = digest(path)
    # When / Then
    with pytest.raises(FileExistsError):
        save_bundle(tmp_path, spec, (np.full((2, 3), .2), predictions[1]))
    assert digest(path) == original


def test_lock_prevents_concurrent_writer_when_another_handle_holds_run(tmp_path: Path) -> None:
    # Given
    # When / Then
    with run_lock(tmp_path), pytest.raises(EvidenceError, match="locked"), run_lock(tmp_path):
        pytest.fail("second writer acquired lock")


def test_lock_releases_after_process_death_when_lockfile_survives(tmp_path: Path) -> None:
    # Given
    script = ("import os,sys; from pathlib import Path; from c44_store import run_lock; "
              "lock=run_lock(Path(sys.argv[1])); lock.__enter__(); os._exit(23)")
    process = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path)], cwd=HERE, check=False)
    assert process.returncode == 23
    # When
    with run_lock(tmp_path):
        atomic_json(tmp_path / "acquired.json", {"locked": True})
    # Then
    assert (tmp_path / "acquired.json").exists()


def test_typed_error_propagates_when_raised_inside_run_lock(tmp_path: Path) -> None:
    # Given / When / Then
    with pytest.raises(EvidenceError, match="intentional"), run_lock(tmp_path):
        raise EvidenceError("intentional")


def test_object_array_is_rejected_before_publication_when_payload_requires_pickle(tmp_path: Path) -> None:
    # Given
    path = tmp_path / "invalid.npz"
    # When / Then
    with pytest.raises(EvidenceError, match="Object arrays"):
        atomic_archive(path, Archive({"ids": np.asarray(["a"], dtype=object)}))
    assert not path.exists()
