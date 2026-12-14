# 18_lever_ab: multi-head gain and a non-destructive OpenAlex branch

Pre-declared 2026-10-18 (Asia/Saigon), before implementation or training.
Initial status: PREDECLARED / NOT RUN. V6 and experiment 17 remain unchanged.
Current status: FINAL REJECT. Kaggle notebook version 2 is COMPLETE; all 15 folds
and the independent verification passed remotely and were rechecked locally.

## Question and primary decision

Can better gain estimates and a separate abstract-only branch improve reading order
without changing which papers V6 selects? A+B is the sole primary arm. A and B are
diagnostic ablations, not alternative winners to promote after seeing results.

PASS requires the A+B pooled three-seed Non-ICLP OOF score, after the existing
non-paper rule, to exceed the paired REF by at least +0.003. Every comparison uses
predictions generated in the same run, with the same folds and input hashes.
Historical REF+rule values (local experiment 17: 0.59374; Kaggle V6: 0.59571)
are provenance, not operands in the gate. A smoke run cannot pass this gate.
Even a PASS does not automatically authorize a competition submission.

## Frozen protocol

- Seeds: 42, 123, 2026; five-fold StratifiedKFold, shuffle=True, keyed by
  normalized venue + "_" + rating, random_state=seed.
- Gain = (rating - 1) / 4. Evaluation excludes ICLP, but training retains it.
- REF: the title-only TF-IDF / cached SciBERT / cached MiniLM recipe in
  `../17_abstracts/evaluate_abstracts.py`, fused with weights 0.25/0.25/0.50.
- Preserve the REF feature construction: fold-local title vocabulary, venue OHE,
  scaled year, author worth/gain TE (m=12, min_count=2), year bins/decay,
  title-probe x author-gain interaction, and venue x year.
- Preserve balanced binary LogisticRegression (C=0.4 text, C=0.2 embeddings),
  max_iter=1000, and weighted RidgeCV (sample_weight=1+3*gain). Ridge alpha grids:
  logspace(0,2.5,20) text; logspace(0.5,3,20) embeddings.
- All arms use the same REF worth probability and fixed threshold 0.42.
  Titles matching `proceeding|preface|front matter|table of contents`, ignoring
  case, are forced to priority zero. Selected priorities are clipped below at
  1e-4. Thus selected IDs and recall must match exactly across arms.
- No Public-score tuning, per-venue thresholds, TOPIC features, fine-tuning,
  hidden labels, or Public/Private membership inference.

## Fixed arms (no weight search)

For each original branch, fit these gain heads on the outer training fold:

1. `gw`: REF weighted RidgeCV, clipped to [0,1].
2. `gu`: the same RidgeCV without sample weights, clipped to [0,1].
3. `go`: ordinal expected gain over five ratings, obtained from four balanced
   LogisticRegression models q[k]=P(rating>k), k=1..4, using the branch's C.
   Project q to non-increasing values using minimum.accumulate across thresholds.
   The implied five class probabilities are 1-q1, q1-q2, q2-q3, q3-q4, q4;
   expected gain is sum(q)/4. This is a cumulative ordinal head, not multinomial
   softmax. No calibration or alternate projection is searched.

`h = 0.50*gw + 0.25*gu + 0.25*go`.

- REF gain: original branch-weighted `gw`.
- A gain: original branch-weighted `h`; REF probability is unchanged.
- B: a fourth branch on abstract text ONLY. Keep every original feature/model
  intact. TF-IDF settings are the REF word 1-2gram / 5000 features / min_df=2 /
  sublinear_tf / English stopwords. Fit its vocabulary and heads only on outer
  training rows with an abstract. Append REF metadata computed from the whole
  outer training fold, never from validation labels. C=0.4; text Ridge grid.
  Where an abstract exists, gain = 0.85*REF_gain + 0.15*gw4; otherwise exactly
  REF_gain. Branch 4 does not contribute a worth probability.
- A+B: where an abstract exists, gain = 0.85*A_gain + 0.15*h4; otherwise
  exactly A_gain. The fourth branch uses the same three gain heads as A.

OpenAlex input is the frozen currently fetched `../17_abstracts/abstracts_raw.jsonl`,
keyed by (split,id), last record wins, as in experiment 17. Missing abstracts are
an explicit part of the design. Test-title fetching is incomplete; no fetching
is included here, and later fetching must not silently change this run's inputs.
Source: https://openalex.org/ and https://docs.openalex.org/ (public external data
allowed by competition rules). Cache models: allenai/scibert_scivocab_uncased and
sentence-transformers/all-MiniLM-L6-v2; titles only, as previously cached.

## Evidence and execution

- Persist package versions, seeds/fold indices, input SHA-256 hashes, abstract
  coverage, head predictions, per-seed and pooled Score/Q/R, selection counts,
  deltas, and primary verdict in `metrics.json`, `oof_predictions.npz`, `run.log`.
- Decisive only after all 15 folds: one OOF prediction per row per seed,
  finite predictions, identical selection/recall across arms, exact missing-
  abstract behavior, and paired REF on the same caches and partitions.
- Recompute metrics and the gate independently from downloaded OOF arrays.
- A real-data smoke run checks plumbing and REF parity only; never promotes an arm.
- Kaggle target: private `taletp/18-lever-ab-oof`, T4, internet off, competition
  source `assignment-data-mining-261`, private assets
  `taletp/co3029-lever-ab-assets`. Only explicitly whitelisted data/code may be
  uploaded; never keys, credential files, submissions, or the entire repository.
- Ridge/LogisticRegression run on CPU even when T4 is enabled. Cached transformer
  embeddings are reused, so this experiment does not claim GPU-accelerated fits.
- Run dry-runs before account-changing commands. Proceed only under the user's
  explicit authorization, including an express request to proceed without asking.
- No commits, pushes, final-CSV changes, or competition submissions in this run.

## Results

The private Kaggle job was created as `taletp/18-lever-ab-paired-oof` (Kaggle
normalized the notebook title rather than the initially requested slug).
Hardware log: two Tesla T4 GPUs available; the sklearn heads used CPU as declared.
All 15 folds completed in 323.96 seconds of evaluator time in version 1 and
323.10 seconds in the successful confirmation run (version 2). REF reproduced the
experiment-17 twin, including per-seed +rule scores 0.59686/0.59577/0.59070.
The frozen abstracts cover 1878/2494 train and 327/596 test rows.

### Primary paired scale (legacy stable row-order ties, as pre-declared)

| Arm | Pooled Score | Q | R | Delta vs paired REF |
|---|---:|---:|---:|---:|
| REF | 0.59373839 | 0.47885305 | 0.78115016 | 0 |
| A | 0.59268980 | 0.47749041 | 0.78115016 | -0.00104859 |
| B | 0.59354932 | 0.47860714 | 0.78115016 | -0.00018907 |
| A+B (primary) | 0.59237841 | 0.47708633 | 0.78115016 | -0.00135998 |

All arms select the same 1299/2038 Non-ICLP training rows after pooling.
A+B loses to paired REF in every seed: -0.00125177 / -0.00120658 / -0.00111299.
The expected selection/recall invariance holds; the new heads reduce Q instead
of improving ranking. Neither diagnostic arm is promoted. **Gate: REJECT.**

### Verification correction (no model or weight change)

Version 1's final verifier incorrectly asserted equality between historical
row-order tie scoring and official string-ID tie scoring. Two selected REF/B
rows have equal priority; the two tie conventions legitimately give different Q.
Training and all OOF artifacts were already complete before this assertion failed.
`audit_ties.py` reproduced the discrepancy directly from the saved arrays; gain
reconstruction matched exactly (maximum difference zero for all four arms).

The corrected verifier strictly reproduces the historical metrics AND reports
the official tie-policy audit separately. A synthetic two-item, unequal-label
tie fixture checks the known Q under each policy. No tolerance was relaxed and
no training, feature, score, head, blend, or threshold source was changed.
Source hashes and all 15 fold assignments are verified against the archived
runtime sources; raw training labels are used only for these OOF evaluations.

Official string-ID pooled scores: REF 0.59327311, A 0.59268980,
B 0.59308386, A+B 0.59237841; primary delta -0.00089471. **Also REJECT.**
The historical comparison remains the pre-declared primary scale; the official
audit cannot be used to pick a different winner. Both scales support keeping V6.

Version 2 completed successfully on Kaggle using private asset dataset version 2.
Every array saved in `oof_predictions.npz` is EXACTLY identical between notebook
versions 1 and 2, including all head predictions, probabilities, folds, masks,
and pooled priorities. The fix changed only verification and its regression
fixture. The final evidence is in `kaggle_output/`; version-1 forensic evidence
is retained separately in `evidence_v1/`. Each contains exact runtime sources
in a ZIP and checksums; the final run also preserves the original pre-declaration
snapshot and uploaded asset manifest. The local notebook received import-order
and explicit-default `check=False` lint fixes after version 2; no model code
or execution semantics changed.

### Reproduction

From the repository root:

```powershell
python experiments/18_lever_ab/check_pipeline.py
python experiments/18_lever_ab/evaluate_lever_ab.py --smoke
python experiments/18_lever_ab/check_pipeline.py --reference-smoke experiments/18_lever_ab/smoke_output
python experiments/18_lever_ab/evaluate_lever_ab.py
python experiments/18_lever_ab/verify_results.py experiments/18_lever_ab/output --save
```

Local dependencies use the repository's `requirements.txt`. Kaggle version 1 used
Python 3.13.15, numpy 2.1.3, pandas 2.3.3, scipy 1.16.3, sklearn 1.6.1.
Version-specific environment and hashes are saved in each run's `metrics.json`.
`kaggle/18_lever_ab/prepare_assets.py` stages only the whitelisted private assets;
the notebook validates their manifest, checks contracts, runs OOF, and independently
verifies the outputs. `collect_artifacts.py` preserves the downloaded predictions,
metrics, verifier result, log, and exact runtime source ZIP in this experiment.

No candidate CSV was generated and no competition submission was made: the
primary arm failed the +0.003 gate. The later request to submit after completion
was treated as conditional on that existing gate, not as authorization to remove it.
`submissions/v6_ref_nonpaper_th42.csv` remains byte-identical to its locked SHA-256.
