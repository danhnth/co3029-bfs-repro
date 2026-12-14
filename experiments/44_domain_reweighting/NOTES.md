# Experiment 44: domain reweighting

## Current result: completed, integrity PASS / scientific REJECT

The resumable runtime blocker is fixed. A NEW run,
[run_20261028T144604_955258Z](run_20261028T144604_955258Z/), completed all **180
arm/fold bundles** across four bounded invocations (57/56/57/10 new bundles),
with every restart validating and reusing earlier checkpoints. Four measured
training invocations totaled **3,522.403605 seconds**. A subsequent completed-run
resume reused all **180** checkpoints with **zero new fits** and no overwrite.

[RESULTS.md](RESULTS.md) records the complete evidence and failed gates. Main
pooled PRIMARY **0.588636794386** versus fresh paired REF **0.593273111408** gives
delta **-0.004636317021399661**; Q delta **-0.025028169894154295**, R delta
**+0.05830670926517578**. All three seed Score deltas are negative; quota winrate
is **37.9%**, p05 **-0.014322877047929538**. PRIMARY also loses to VENUE.
Duplicate and year stress deltas are negative, and year Q loses its required
positive sign. Only the recall-delta gate passes. All ESS stop checks pass.

The runner, a separate verifier process, and the zero-fit completed-run resume
each report **integrity PASS / efficacy REJECT**. No model, weighting, split,
threshold, statistical protocol or gate was changed after training began. No
candidate or submission was created. The remaining sections preserve the earlier
preparation and legacy interrupted-run history; their incomplete verdict is not
the status of the NEW completed run.

## Resumable I/O revision

The original interrupted attempt below is preserved unchanged and cannot be
resumed. The new `resumable_v1` format starts a new run under current source
hashes. [RESUMING.md](RESUMING.md) documents the bounded-invocation procedure,
atomic checkpoints, source/environment/plan checks, locking, corruption handling
and independent second metric derivation. PROTOCOL.md, model code, weighting,
splits, original scalar scorer and all efficacy gates remain unchanged.

Before any new real training: **49 tests passed in 28.99 seconds**, Ruff reported
all checks passed, the programming checker reported no violations in 11 changed
Python files (including size limits), and LSP diagnostics were clean on all 11.
New tests include a subprocess dying before checkpoint publication, lock release
after process death, valid restart reuse using real synthetic feature/head fits,
source/environment/plan identity rejection, legacy-run refusal, checkpoint schema/
row/weight/prediction corruption, exclusive no-overwrite publication, and an
independently derived metric against hand and randomized fixtures.

The tests also exposed a runtime-only exception issue: Python contextlib must
assign exception tracebacks, so the EvidenceError dataclass is now mutable for
that compatibility. Archive publication rejects object arrays rather than ever
requiring pickle. Neither change affects the predeclared statistical procedure.

This preparation record predates the real completed run described above and
is not itself a real efficacy or integrity result.

## Hypothesis and implementation

Fixed label-free venue/year/embedding density ratios may make V6 training better
match its held-out non-ICLP target population. PRIMARY must beat freshly fitted
REF under every declared efficacy/robustness requirement and strictly beat VENUE
for the detailed-adaptation interpretation. See [PROTOCOL.md](PROTOCOL.md),
written before real fitting, for exact algorithms, clipping, ESS stop, seeds,
splits, scoring and gates. No method was changed after observing a real outcome.

Implemented entry points:

- `run_44.py`: offline, two-thread CPU, new exclusive timestamp directory, all four
  arms with all three branches and both weighted heads, main and refitted stress.
- `verify_44.py RUN_DIRECTORY`: reconstruct input/source/protocol hashes, folds,
  groups, OOF row/seed alignment, eligible source masks, ESS, six-decimal priorities,
  selection masks, independent scalar Score/Q/R, quota draws and final gates.
- `c44_inputs.py`: original training CSV and two existing training caches only;
  actual Test.csv and archived predictions are not used or needed.

## Verification completed

`python -B -m pytest -q -p no:cacheprovider experiments/44_domain_reweighting`

**25 passed**, 31.56 seconds. Tests include real synthetic feature/head fits,
poisoned held-out labels, weighting and ESS, independent hand-computed metrics,
serialization/text-ID ties, quota draws and boundary gates, duplicate/year split
isolation, stress Q-sign failure, and full synthetic archive verification with
fold/priority/mask/hash corruption. Synthetic integrity PASS is not an efficacy
PASS. One initial fixture assignment used an integer poison in a Boolean column;
that fixture was corrected to invert the Boolean values before the passing run.

`python -B -m ruff check experiments/44_domain_reweighting`: **all checks passed**.
LSP diagnostics on all ten new Python files: **no diagnostics found**.
After the post-interruption source audit, the suite passed again: **25 passed in
28.29 seconds**. The programming rule checker reported **no violations in 10
files**, including its 250-pure-line size limit. Ruff still passed but warned
that the custom checker-specific `PANDAS_OK` waiver codes are not Ruff rule codes;
these two markers document mandatory frozen DataFrame interoperability, not a
runtime defect or suppression of a real Ruff finding.

Architectural audit: modules have separate data-boundary, split, weighting,
training, scoring, execution and verification responsibilities. Closed arm
dispatch is exhaustive. No untyped escape annotations, broad catches, new
defensive fallback algorithms, logging framework, over-three-argument functions,
or destructive-action rechecks were added. The tests exercise numeric behavior
and archive integrity rather than pinning protocol prose.

## Authorized real CPU attempt: incomplete, no efficacy verdict

Command: `python -B experiments/44_domain_reweighting/run_44.py`

Evidence directory: [run_20261028T140933_518279Z](run_20261028T140933_518279Z/).
It contains the protocol snapshot, source/input hashes and environment manifest,
57 append-only completed-fit events, and an explicit post-interruption blocker.
Environment: Python 3.12.10, NumPy 2.5.2, SciPy 1.18.0, scikit-learn 1.9.0.

The host killed the command at **1,200 seconds**. The last completed event was
main, seed 2026, fold 4, REF, at 1184.6675624 seconds. Thus **57/180** planned
arm/fold bundles (each three branches times two heads) completed. All four arms
completed seeds 42 and 123 and seed 2026 folds 0-3; only REF completed its last
main fold. Completed PRIMARY main folds had ESS above 50% of eligible rows,
but that is not an ESS pass for the incomplete experiment.

The runner persists raw OOF arrays after each complete scenario, not per fit.
Therefore this interrupted attempt has **no complete saved OOF archive**, no
recoverable partial predictions, and **no real Score/Q/R, quota, stress, or
PRIMARY-versus-VENUE verdict**. The independent scorer was tested synthetically;
real OOF verification cannot be run without a complete archive. Do not treat
the partial fit log as a result or infer anything from historical REF scores.

Typical observed arm/fold fits took about 17-28 seconds. Completing all 180
bundles is estimated to require roughly an hour or more on this CPU, with
year-block sizes and machine load affecting runtime. A fresh run requires a
longer-lived local terminal (the existing interrupted directory is never reused
or overwritten). No source or statistical protocol adjustments are required:

```text
python -B experiments/44_domain_reweighting/run_44.py
python -B experiments/44_domain_reweighting/verify_44.py <new_complete_run_directory>
```

## Original interrupted attempt conclusion (historical)

**NON_DECISIVE_INCOMPLETE: runtime blocker.** No gate is claimed passed. Neither
stress was executed. No candidate, test prediction file, submission or promotion
was created. Existing experiment source files, dependencies and locked artifacts
were not modified. No git operations, installs or remote services were used.

Post-interruption source audit added explicit frozen-API pandas waivers and
replaced two equivalent arm conditionals with exhaustive matches. These do not
change algorithms, settings or the protocol. The interrupted manifest correctly
retains the pre-audit source hashes; it is not a current-source verification PASS.
No incomplete artifact was overwritten or relabeled as a complete run.

Reproducibility caveats are declared in the protocol: caches have positional row
alignment without independent ID manifests and are not assumed production-identical;
the frozen author/probe feature recipe retains its historical training self-inclusion
and RidgeCV behavior. All comparisons must use the same-run freshly fitted REF.
