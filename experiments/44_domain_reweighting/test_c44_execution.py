from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import c44_execute
import c44_resume
import pytest
import test_c44
from c44_checkpoint import BundleKey
from c44_contract import HERE, FloatArray, IntArray
from c44_inputs import Dataset
from c44_model import Fold, predict_fold
from c44_store import read_archive, run_lock
from c44_weights import Weights
from threadpoolctl import threadpool_limits

sample_dataset = test_c44.synthetic


def test_bounded_restart_skips_durable_fit_when_next_invocation_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_dataset: Dataset,
) -> None:
    # Given
    synthetic = replace(sample_dataset, rows=replace(sample_dataset.rows, ids=sample_dataset.rows.ids.astype(str)))
    root = tmp_path / "experiment"
    root.mkdir()
    (root / "PROTOCOL.md").write_bytes((HERE / "PROTOCOL.md").read_bytes())
    output = root / "run_restart"
    output.mkdir()
    monkeypatch.setattr(c44_resume, "HERE", root)
    monkeypatch.setattr(c44_resume, "identity", lambda: {"synthetic": "fixed"})
    monkeypatch.setattr(c44_execute, "load", lambda: synthetic)
    clock = [0.]
    fitted = []

    def fit(data: Dataset, fold: Fold, weighted: tuple[IntArray, Weights]) -> tuple[FloatArray, FloatArray]:
        result = predict_fold(data, fold, weighted)
        fitted.append(weighted[0].copy())
        clock[0] += 2.
        return result

    monkeypatch.setattr(c44_execute, "predict_fold", fit)
    monkeypatch.setattr(c44_execute.time, "perf_counter", lambda: clock[0])
    with run_lock(output), threadpool_limits(limits=2):
        c44_execute.run(output, 1.)
    first = output / "checkpoints" / BundleKey("main", 0, 0, 0).filename
    original = first.read_bytes()
    # When
    with run_lock(output), threadpool_limits(limits=2):
        c44_execute.run(output, 1.)
    # Then
    assert len(fitted) == 2 and len(list((output / "checkpoints").glob("*.npz"))) == 2
    assert original == first.read_bytes()
    assert read_archive(first).arrays["p"].shape == (16, 3)
    assert not (output / "completed.json").exists()
    assert len(list(output.glob("paused_*.json"))) == 2
