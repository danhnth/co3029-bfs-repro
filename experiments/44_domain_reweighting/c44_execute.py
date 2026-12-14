"""Resume-aware experiment execution without changes to training or scoring policy."""
from __future__ import annotations

import time
from pathlib import Path
from uuid import uuid4

import numpy as np
from c44_checkpoint import BundleKey, BundleSpec, load_bundle, save_bundle
from c44_contract import ARMS, SCENARIOS, SEEDS, Json, digest, require
from c44_evaluate import evaluate, serialized_priorities
from c44_inputs import load
from c44_model import Fold, predict_fold, prepare_weights
from c44_resume import create_manifest, resume_identity, validate_plan
from c44_splits import build_splits
from c44_store import Archive, atomic_json, ensure_archive, ensure_json
from c44_weights import Arm

ARM_TYPES: tuple[Arm, ...] = ("REF", "DROP_ICLP", "VENUE", "PRIMARY")


def run(output: Path, budget_seconds: float) -> None:
    start = time.perf_counter()
    data = load()
    splits, groups = build_splits(data)
    plan = Archive({"ids": data.rows.ids, "groups": groups, **splits})
    run_identity = (resume_identity(output) if (output / "manifest.json").exists()
                    else create_manifest(output, plan))
    validate_plan(output, plan)
    valid_names = {BundleKey(s, i, f, a).filename for s in SCENARIOS
                   for i in range(3) for f in range(5) for a in range(4)}
    require(all(path.name in valid_names for path in (output / "checkpoints").glob("*.npz")),
            "Unexpected published checkpoint")
    fitted, reused = 0, 0
    hashes: dict[str, str] = {}
    for scenario in SCENARIOS:
        fold_ids = splits[scenario]
        p = np.full((3, len(groups), 4, 3), np.nan)
        g = np.full_like(p, np.nan)
        weights = np.zeros((3, 5, 4, len(groups)))
        ess = np.zeros((3, 5, 4))
        eligible = np.zeros((3, 5, 4), dtype=np.int64)
        for seed_index, seed in enumerate(SEEDS):
            for fold_id in range(5):
                fold = Fold(np.flatnonzero(fold_ids[seed_index] != fold_id),
                            np.flatnonzero(fold_ids[seed_index] == fold_id), seed)
                weighted = [prepare_weights(data, fold, arm) for arm in ARM_TYPES]
                for arm_index, (arm, value) in enumerate(zip(ARMS, weighted, strict=True)):
                    key = BundleKey(scenario, seed_index, fold_id, arm_index)
                    spec = BundleSpec(run_identity, key, data.rows.ids, fold, value)
                    saved = load_bundle(output, spec)
                    if saved is None:
                        if time.perf_counter()-start >= budget_seconds:
                            atomic_json(output / f"paused_{uuid4().hex}.json", {
                                "status": "PAUSED_NOT_COMPLETE", "new_bundles": fitted,
                                "reused_bundles": reused, "next_checkpoint": key.filename,
                                "elapsed_s": time.perf_counter()-start})
                            print(f"PAUSED {output.name}: new={fitted} reused={reused} next={key.filename}", flush=True)
                            return
                        saved = predict_fold(data, fold, value)
                        require(resume_identity(output) == run_identity, "Identity changed during training")
                        save_bundle(output, spec, saved)
                        fitted += 1
                        print(f"CHECKPOINT {key.filename} elapsed={time.perf_counter()-start:.1f}s", flush=True)
                    else:
                        reused += 1
                    train, audit = value
                    weights[seed_index, fold_id, arm_index, train] = audit.values
                    ess[seed_index, fold_id, arm_index] = audit.ess
                    eligible[seed_index, fold_id, arm_index] = audit.eligible
                    p[seed_index, fold.validation, arm_index] = saved[0]
                    g[seed_index, fold.validation, arm_index] = saved[1]
        priorities = np.asarray([serialized_priorities(a, b, data.rows.nonpaper)
                                 for a, b in zip(p, g, strict=True)])
        pooled = serialized_priorities(p.mean(axis=0), g.mean(axis=0), data.rows.nonpaper)
        path = output / f"{scenario}.npz"
        ensure_archive(path, Archive({"ids": data.rows.ids, "labels": data.rows.labels, "venues": data.rows.venues,
            "nonpaper": data.rows.nonpaper, "seeds": np.asarray(SEEDS), "folds": fold_ids, "groups": groups,
            "p": p, "g": g, "priorities": priorities, "pooled": pooled, "selected": priorities > 0,
            "pooled_selected": pooled > 0, "weights": weights, "ess": ess, "eligible": eligible}))
        hashes[path.name] = digest(path)
        ensure_json(output / f"{scenario}_metrics.json", evaluate(data.rows, (p, g), scenario == "main"))
    require(resume_identity(output) == run_identity, "Identity changed before completion")
    from c44_inputs import identity
    ensure_json(output / "completed.json", {"archives": hashes, "identity": identity()})
    from verify_44 import verify
    result = verify(output)
    ensure_json(output / "verification.json", result)
    session: dict[str, Json] = {"status": "COMPLETE", "new_bundles": fitted, "reused_bundles": reused,
                                "elapsed_s": time.perf_counter()-start}
    atomic_json(output / f"session_{uuid4().hex}.json", session)
    print(f"COMPLETE {output.name}: integrity={result['integrity']} efficacy={result['efficacy']}", flush=True)
