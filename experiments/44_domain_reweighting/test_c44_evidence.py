from __future__ import annotations

import shutil
from pathlib import Path
from typing import Literal, assert_never

import numpy as np
import pytest
import verify_44
from c44_contract import HERE, SCENARIOS, SEEDS, EvidenceError, Rows, digest, write_json
from c44_evaluate import evaluate, serialized_priorities


@pytest.mark.parametrize("mutation", ["valid", "fold", "serialization", "mask", "hash"])
def test_verifier_detects_corruption_when_archives_are_synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    mutation: Literal["valid", "fold", "serialization", "mask", "hash"],
) -> None:
    # Given
    venues = np.repeat(["cav", "lics", "kr", "lpnmr"], [120, 100, 80, 25])
    n = len(venues)
    rows = Rows(np.arange(n).astype(str), np.resize([1, 2, 5], n), venues, np.zeros(n, bool))
    folds = np.tile(np.arange(n) % 5, (3, 1))
    groups = np.arange(n)
    p = np.full((3, n, 4, 3), .6)
    g = np.full_like(p, .4)
    values = np.asarray([serialized_priorities(a, b, rows.nonpaper) for a, b in zip(p, g, strict=True)])
    pooled = serialized_priorities(p.mean(axis=0), g.mean(axis=0), rows.nonpaper)
    weights = np.zeros((3, 5, 4, n))
    for seed in range(3):
        for fold in range(5):
            weights[seed, fold, :, folds[seed] != fold] = 1
    eligible = np.count_nonzero(weights, axis=-1)
    pins = {"synthetic": "fixture"}
    monkeypatch.setattr(verify_44, "identity", lambda: pins)
    from types import SimpleNamespace
    monkeypatch.setattr(verify_44, "load", lambda: SimpleNamespace(rows=rows))
    monkeypatch.setattr(verify_44, "build_splits", lambda data: ({s: folds for s in SCENARIOS}, groups))
    shutil.copyfile(HERE / "PROTOCOL.md", tmp_path / "PROTOCOL.md")
    write_json(tmp_path / "manifest.json", {"identity": pins})
    hashes = {}
    for scenario in SCENARIOS:
        arrays = {"ids": rows.ids, "labels": rows.labels, "venues": rows.venues,
            "nonpaper": rows.nonpaper, "seeds": np.asarray(SEEDS), "folds": folds.copy(),
            "groups": groups, "p": p, "g": g, "priorities": values.copy(), "pooled": pooled,
            "selected": values > 0, "pooled_selected": pooled > 0,
            "weights": weights, "ess": eligible.astype(float), "eligible": eligible}
        if scenario == "main":
            match mutation:
                case "fold": arrays["folds"][0, 0] = 4
                case "serialization": arrays["priorities"][0, 0, 0] += .000001
                case "mask": arrays["selected"][0, 0, 0] = False
                case "valid" | "hash": pass
                case unreachable: assert_never(unreachable)
        path = tmp_path / f"{scenario}.npz"
        np.savez_compressed(path, **arrays)
        hashes[path.name] = digest(path)
        write_json(tmp_path / f"{scenario}_metrics.json", evaluate(rows, (p, g), scenario == "main"))
    write_json(tmp_path / "completed.json", {"identity": pins, "archives": hashes})
    if mutation == "hash":
        with (tmp_path / "main.npz").open("ab") as stream:
            stream.write(b"tampered")
    # When / Then
    match mutation:
        case "valid":
            result = verify_44.verify(tmp_path)
            assert result["integrity"] == "PASS" and result["efficacy"] == "REJECT"
        case "fold" | "serialization" | "mask" | "hash":
            with pytest.raises(EvidenceError):
                verify_44.verify(tmp_path)
        case unreachable:
            assert_never(unreachable)
