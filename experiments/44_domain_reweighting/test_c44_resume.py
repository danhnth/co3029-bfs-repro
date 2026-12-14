from __future__ import annotations

from pathlib import Path

import c44_resume
import numpy as np
import pytest
from c44_contract import HERE, EvidenceError, Rows
from c44_crosscheck import vector_metric
from c44_evaluate import metric
from c44_resume import create_manifest, resume_identity
from c44_store import Archive, atomic_json


@pytest.mark.parametrize("mutation", ["unchanged", "source", "environment", "plan", "legacy"])
def test_resume_checks_identity_before_any_write_when_run_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    # Given
    root = tmp_path / "experiment"
    root.mkdir()
    (root / "PROTOCOL.md").write_bytes((HERE / "PROTOCOL.md").read_bytes())
    output = root / "run_synthetic"
    output.mkdir()
    monkeypatch.setattr(c44_resume, "HERE", root)
    monkeypatch.setattr(c44_resume, "identity", lambda: {"source": "original"})
    if mutation == "legacy":
        atomic_json(output / "manifest.json", {"identity": {"source": "original"}})
    else:
        original = create_manifest(output, Archive({"ids": np.arange(4)}))
    if mutation == "source":
        monkeypatch.setattr(c44_resume, "identity", lambda: {"source": "changed"})
    if mutation == "environment":
        monkeypatch.setattr(c44_resume, "environment", lambda: {"python": "different"})
    if mutation == "plan":
        with (output / "plan.npz").open("ab") as stream:
            stream.write(b"corrupt")
    before = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
    # When / Then
    if mutation == "unchanged":
        assert resume_identity(output) == original
    else:
        with pytest.raises(EvidenceError):
            resume_identity(output)
    assert before == {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}


def test_second_metric_matches_hand_formula_when_priorities_tie() -> None:
    # Given
    rows = Rows(np.asarray(["2", "10", "3"]), np.asarray([1, 5, 3]), np.repeat("cav", 3), np.zeros(3, bool))
    # When
    result = vector_metric(rows, np.ones(3))
    # Then
    assert result.q == pytest.approx((1+.5/np.log2(4))/(1+1/np.log2(3)+1/np.log2(4)))
    assert result.r == 1


def test_second_metric_agrees_when_randomized_scores_include_zeros_and_ties() -> None:
    # Given
    rng = np.random.default_rng(440)
    rows = Rows(np.arange(500).astype(str), rng.integers(1, 6, 500), np.repeat("cav", 500), np.zeros(500, bool))
    priorities = rng.integers(0, 5, 500).astype(float)
    # When
    first, second = metric(rows, priorities), vector_metric(rows, priorities)
    # Then
    assert [second.score, second.q, second.r] == pytest.approx([first.score, first.q, first.r], abs=1e-12)
    assert second.selected == first.selected
