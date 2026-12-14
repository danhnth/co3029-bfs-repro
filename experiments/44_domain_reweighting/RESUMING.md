# Resumable execution (I/O-only revision)

PROTOCOL.md and all statistical/model/split/weighting/gate code are unchanged.
This revision changes only execution durability and adds an independent metric
cross-check. It cannot resume run_20261028T140933_518279Z or any legacy run.

From the repository root, use the existing installed environment:

```text
python -B -m pytest -q -p no:cacheprovider experiments/44_domain_reweighting
python -B experiments/44_domain_reweighting/run_44.py --budget-seconds 1080
```

The command prints a NEW exclusive run directory. For each subsequent invocation:

```text
python -B experiments/44_domain_reweighting/run_44.py --resume experiments/44_domain_reweighting/run_TIMESTAMP --budget-seconds 1080
```

Repeat that same resume command until it prints COMPLETE, then independently run:

```text
python -B experiments/44_domain_reweighting/verify_44.py experiments/44_domain_reweighting/run_TIMESTAMP
```

The default budget is 1080 seconds per invocation, checked between complete
arm/fold bundles. Budget is a scheduling limit, not a gate or a model setting.
One in-progress bundle can exceed it; a hard external kill loses only that bundle.
All four arms' weights/ESS are computed and checked before ANY supervised fit
in the fold, exactly as before. There is no outcome-dependent stopping decision.

## Durability and identity

- Manifest format `resumable_v1`, unique 128-bit run token, all current source/input
  hashes, original protocol hash, software versions and thread count must agree.
- Immutable plan pins IDs, original folds, duplicate groups and year folds. It is
  reconstructed and compared on restart. Source/input identity is checked again
  after each new fit and before publishing its predictions.
- Each final `checkpoints/<scenario>_<seed>_<fold>_<arm>.npz` binds the run token,
  identity fingerprint, split/arm, ordered eligible and held-out IDs/indices,
  full three-branch worth/gain predictions, actual weights, ESS and source count.
- Checkpoints carry a canonical payload SHA256 and whole-file SHA256 seal. Load
  validates schema, identity, row order, exact recomputed weights/ESS, float64
  prediction shape and finite [0,1] values. Invalid published files stop the run;
  they are never silently retrained, deleted, repaired, or overwritten.
- Writers flush+fsync a unique `.partial`, then use an exclusive atomic hard link
  to publish its final name. Existing final names cannot be replaced. Orphan
  partial files are ignored and preserved; only final validated names count.
  The filesystem must support hard links (the local Windows NTFS workspace does).
- A nonblocking OS lock prevents concurrent writers and releases on process death;
  the persistent run.lock file alone does not imply an active lock/completed run.
- Completed scenario archives and JSON reports are also published atomically.
  On restart, existing artifacts are compared, not overwritten. `completed.json`
  is published only after all 180 validated bundles and three complete scenarios.
  `verification.json` distinguishes integrity PASS from scientific efficacy.
- `paused_<uuid>.json` is an invocation record, never a completion marker.
  Every failure record also has a unique name. No historical artifact is reused.

The verifier compares all individual checkpoints with assembled OOF arrays, and
reconstructs scoring. A second, vectorized metric implementation independently
checks every seed/pooled Score/Q/R/selection count and main quota summaries at
1e-12 numeric tolerance. The existing scalar metric and strict original gates
remain the only efficacy decision rule; that tolerance does not relax a gate.

No source edits are allowed during a run. If source, data, environment or protocol
changes, start a NEW run. Never edit a manifest or checkpoint to bypass identity.
