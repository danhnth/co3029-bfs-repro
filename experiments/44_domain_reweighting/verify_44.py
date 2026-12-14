#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "scikit-learn", "pandas"]
# ///
# How to run: python -B experiments/44_domain_reweighting/verify_44.py RUN_DIRECTORY
"""Reconstruct OOF identity, split isolation, weight gates and scalar scoring."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
from c44_checkpoint import BundleKey, BundleSpec, load_bundle
from c44_contract import SCENARIOS, SEEDS, Json, digest, require
from c44_crosscheck import crosscheck
from c44_evaluate import Metric, evaluate, serialized_priorities, stress_gates
from c44_inputs import identity, load
from c44_model import Fold, prepare_weights
from c44_resume import resume_identity, validate_plan
from c44_splits import build_splits
from c44_store import Archive, read_archive
from c44_weights import Arm


def verify(output: Path) -> dict[str, Json]:
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    complete = json.loads((output / "completed.json").read_text(encoding="utf-8"))
    require(manifest["identity"] == complete["identity"] == identity(), "Source/input hash drift")
    require(digest(output / "PROTOCOL.md") == digest(Path(__file__).parent / "PROTOCOL.md"), "Protocol drift")
    data = load()
    splits, groups = build_splits(data)
    resumable = manifest.get("format") == "resumable_v1"
    run_identity = resume_identity(output) if resumable else None
    if resumable:
        validate_plan(output, Archive({"ids": data.rows.ids, "groups": groups, **splits}))
    reports = {}
    for scenario in SCENARIOS:
        path = output / f"{scenario}.npz"
        require(digest(path) == complete["archives"][path.name], "Archive hash drift")
        if resumable:
            read_archive(path)
        with np.load(path, allow_pickle=False) as z:
            for key, expected in (("ids", data.rows.ids), ("labels", data.rows.labels),
                    ("venues", data.rows.venues), ("nonpaper", data.rows.nonpaper),
                    ("seeds", np.asarray(SEEDS)), ("folds", splits[scenario]), ("groups", groups)):
                require(np.array_equal(z[key], expected), f"OOF {key} alignment drift")
            for key in ("p", "g"):
                require(z[key].shape == (3, len(groups), 4, 3), "Incomplete branch OOF")
                require(bool(np.isfinite(z[key]).all() and (z[key] >= 0).all() and (z[key] <= 1).all()),
                        "Invalid raw predictions")
            require(z["weights"].shape == (3, 5, 4, len(groups)), "Weight audit shape")
            for seed in range(3):
                for fold in range(5):
                    for arm in range(4):
                        eligible = (splits[scenario][seed] != fold)
                        if arm > 0:
                            eligible &= data.rows.venues != "iclp"
                        values = z["weights"][seed, fold, arm]
                        require(bool(np.all(values[~eligible] == 0)), "OOF source/target weight leakage")
                        w = values[eligible]
                        require(bool(np.isfinite(w).all() and (w > 0).all()), "Invalid weights")
                        ess = float(w.sum()**2 / (w @ w))
                        require(abs(float(w.mean())-1) < 1e-12 and ess >= .5*len(w), "Mean/ESS gate")
                        require(abs(ess-z["ess"][seed, fold, arm]) < 1e-9
                                and len(w) == z["eligible"][seed, fold, arm], "ESS evidence drift")
                        if run_identity is not None:
                            fold_spec = Fold(np.flatnonzero(splits[scenario][seed] != fold),
                                             np.flatnonzero(splits[scenario][seed] == fold), SEEDS[seed])
                            arm_types: tuple[Arm, ...] = ("REF", "DROP_ICLP", "VENUE", "PRIMARY")
                            weighted = prepare_weights(data, fold_spec, arm_types[arm])
                            spec = BundleSpec(run_identity, BundleKey(scenario, seed, fold, arm),
                                              data.rows.ids, fold_spec, weighted)
                            saved = load_bundle(output, spec)
                            require(saved is not None, "Missing individual completed checkpoint")
                            a, b = saved
                            require(np.array_equal(a, z["p"][seed, fold_spec.validation, arm])
                                    and np.array_equal(b, z["g"][seed, fold_spec.validation, arm]),
                                    "Checkpoint/OOF prediction mismatch")
                            require(np.array_equal(w, weighted[1].values), "Checkpoint/OOF weight mismatch")
            expected = np.asarray([serialized_priorities(p, g, data.rows.nonpaper)
                                   for p, g in zip(z["p"], z["g"], strict=True)])
            pooled = serialized_priorities(z["p"].mean(axis=0), z["g"].mean(axis=0), data.rows.nonpaper)
            require(np.array_equal(expected, z["priorities"]), "Seed mask/serialization drift")
            require(np.array_equal(pooled, z["pooled"]), "Pooled mask/serialization drift")
            require(np.array_equal(expected > 0, z["selected"])
                    and np.array_equal(pooled > 0, z["pooled_selected"]), "Selection mask drift")
            reports[scenario] = evaluate(data.rows, (z["p"], z["g"]), scenario == "main")
            crosscheck(data.rows, Archive({name: z[name] for name in ("pooled", "priorities")}), reports[scenario])
        saved = json.loads((output / f"{scenario}_metrics.json").read_text(encoding="utf-8"))
        require(reports[scenario] == saved, "Independent scoring drift")
    stress = stress_gates({name: Metric(**reports[name]["delta_primary_ref"])
                          for name in ("duplicate", "year")})
    gates = {**reports["main"]["gates"], **stress,
             "detailed_adaptation": reports["main"]["detailed_adaptation"]}
    return {"integrity": "PASS", "efficacy": "PASS" if all(gates.values()) else "REJECT",
            "gates": gates, "reports": reports, "candidate_created": False}


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]).resolve()), indent=2, sort_keys=True))
