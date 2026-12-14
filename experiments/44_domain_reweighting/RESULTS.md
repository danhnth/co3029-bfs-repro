# Experiment 44: completed resumable CPU run

**Scientific verdict: REJECT. Evidence integrity: PASS.** These are separate
verdicts. No candidate, test predictions, submission or promotion was created.

Evidence: [run_20261028T144604_955258Z](run_20261028T144604_955258Z/), including
[verification.json](run_20261028T144604_955258Z/verification.json), immutable
manifest/plan, 180 individual checkpoints, three OOF archives and their reports.
The predeclared [PROTOCOL.md](PROTOCOL.md) is unchanged; its SHA256 remains
`b36a92f33f7294d0fc64bc51b1cbdf0af72a4bc7e49feb14815c7e3afd15e132`.

## Execution and restart evidence

The new run started at 2026-10-28T14:46:21.941828+00:00 under current source
hashes, not from the legacy interrupted run. All 2,494 training rows have OOF
evidence for seeds 42/123/2026, four arms, and three branches in all scenarios;
scoring uses the 2,038 non-ICLP rows. All 45 outer folds and **180 arm/fold
bundles (1,080 supervised head fits)** completed.

Each invocation used `--budget-seconds 1080`, with a host timeout of 1,200,000 ms.

| Invocation | New bundles | Validated/reused bundles | Measured elapsed seconds | Outcome |
|---|---:|---:|---:|---|
| New run | 57 | 0 | 1093.448360 | Paused, no completion marker |
| Resume 1 | 56 | 57 | 1085.508804 | Paused, no completion marker |
| Resume 2 | 57 | 113 | 1093.785301 | Paused, no completion marker |
| Resume 3 | 10 | 170 | 249.661141 | Complete, integrity PASS, efficacy REJECT |
| Completed-run resume check | 0 | 180 | 57.952864 | Complete, no refitting or overwrite |

The four training invocation durations total **3,522.403605 seconds (58m42.4s)**,
excluding gaps between invocations and the subsequent no-refit check. No host
timeout occurred. The three `paused_*.json` records and two `session_*.json`
records preserve these counters; paused records are explicitly non-completion.

Environment: Python 3.12.10, NumPy 2.5.2, SciPy 1.18.0, scikit-learn 1.9.0,
pandas 3.0.5 at the frozen feature API, threadpoolctl 3.6.0, Windows 11, two
threads. No installs, network, git operations or changes outside experiment 44.

## Main paired pooled results

Raw row predictions are pooled across seeds before applying the frozen .42
threshold/non-paper rule and six-decimal serialization. All scores below use
priority descending / string-ID ascending on non-ICLP rows.

| Arm | Score | Q | R | Selected |
|---|---:|---:|---:|---:|
| Fresh same-run REF | 0.593273111408 | 0.478248063505 | 0.781150159744 | 1299 |
| DROP_ICLP | 0.590326823889 | 0.454292716719 | 0.842651757188 | 1457 |
| VENUE | 0.590764572379 | 0.454811415016 | 0.842651757188 | 1455 |
| PRIMARY | 0.588636794386 | 0.453219893611 | 0.839456869010 | 1456 |

PRIMARY minus REF:

- Score: **-0.004636317021399661** (required >= +0.003).
- Q: **-0.025028169894154295** (required > 0).
- R: **+0.05830670926517578** (required >= -0.005; this gate passes).
- Selected count: +157.
- Seed Score deltas, 42/123/2026: **-0.010393561256378692 /
  -0.0065833897523222 / -0.00115611651574421**. All three are negative.
- 1,000 paired 298-row quota samples: winrate **0.379** (required >= .85),
  fifth percentile **-0.014322877047929538** (required >= 0),
  median **-0.0019782393837503576**.
- PRIMARY minus VENUE pooled Score: **-0.0021277779927852958**. No positive
  detailed-adaptation interpretation is supported.

## Refitted stress results

| Stress | Fresh REF Score | PRIMARY Score | Delta Score | Delta Q |
|---|---:|---:|---:|---:|
| Duplicate/near-duplicate groups | 0.594415136326 | 0.588033533658 | -0.006381602668 | -0.027160002040 |
| Contiguous year blocks | 0.585878945485 | 0.580865776109 | -0.005013169376 | -0.016512508896 |

Both required stress Score deltas are negative, and year stress loses the
required positive Q sign. Year blocks are identical across seeds by declaration;
the deterministic sklearn heads yield identical serialized year-stress seed
metrics. These are not three independent year partitions. Year PRIMARY does beat
its VENUE control, but that does not rescue the failed main interpretation or
the negative paired year-stress delta versus REF.

Every checkpoint passed the mean-one and ESS>=50%-of-eligible-source checks.
Minimum ESS/source-count ratios across all arms/folds were:

| Scenario | Minimum ESS fraction |
|---|---:|
| Main | 0.9543632246643896 |
| Duplicate stress | 0.9480232289551859 |
| Year stress | 0.5173979627956865 |

The year minimum is close to, but above, the unchanged .50 stop gate. This
diagnostic was computed after completion; it did not lead to any clipping,
weighting or gate change. The three scenario archives total 5,280,113 bytes;
the single NumPy evidence-summary pass took 0.017226 seconds.

## Verification

- Before real fits: **49 pytest tests passed in 28.99 seconds**. Ruff passed;
  all 11 changed Python files had clean LSP diagnostics and passed the programming
  checker, including the size ceiling.
- Tests cover genuine synthetic feature/head fits across restart, process death
  before atomic publication, OS lock release, source/environment/plan mismatch,
  legacy-run refusal, corrupt/stale checkpoints, exact row and weight alignment,
  forbidden overwrites, and independently derived scoring.
- The runner verified the full real evidence; a **separate process** then ran
  `verify_44.py` successfully with the same integrity PASS / efficacy REJECT.
- The verifier checks source/input hashes, protocol, plan/folds/groups, all
  individual checkpoint seals/identities/weights/predictions, OOF assembly,
  serialization/masks, original scalar scoring and a second vectorized derivation
  of seed/pooled metrics and quota summaries. Numeric agreement tolerance is
  1e-12; original efficacy gate boundaries are not relaxed.
- A completed-run resume validated/reused **all 180 checkpoints with zero new
  fits**, compared existing artifacts rather than overwriting them, and verified
  the same result again.

Only the recall-delta gate passed; the other nine final gates failed. On this
run, the three non-ICLP-source treatments select more papers but lose Q relative
to REF. This is a negative result for this fixed experiment, not grounds for
post-hoc retuning or a submission.

## Reliable commands

The completed run can be checked without new fitting:

```text
python -B experiments/44_domain_reweighting/verify_44.py experiments/44_domain_reweighting/run_20261028T144604_955258Z
python -B experiments/44_domain_reweighting/run_44.py --resume experiments/44_domain_reweighting/run_20261028T144604_955258Z --budget-seconds 1080
```

To independently retrain, start with no `--resume`, then resume only the newly
printed directory. Keep sources/environment unchanged. Never resume, repair,
or repin the legacy `run_20261028T140933_518279Z`.
