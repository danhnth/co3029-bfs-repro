# Experiment 44: predeclared domain reweighting

Declared before any experiment-44 real model outcome. No candidates, test
predictions, submissions, network, dependency changes, or archived REF predictions.
All runs are new, exclusive timestamp directories. The run snapshots this document,
source/input SHA256 hashes, versions, folds, weights, raw branch predictions,
six-decimal OOF priorities and independently reconstructed metrics.

## Estimand and frozen recipe

PRIMARY tests label-free covariate adaptation against same-run REF. Controls:
DROP_ICLP removes ICLP; VENUE corrects venue proportions; PRIMARY adds within-venue
year/title-embedding adaptation. REF uses all training venues with unit weights.
The other three arms exclude ICLP before fitting any upstream features. Each arm
fits exp18 reference.build_features unchanged on its own eligible training rows:
word TF-IDF, author smoothing including frozen training self-inclusion, title probe,
year/venue/interactions, SciBERT and MiniLM. No exp24 de-self-inclusion treatment.
Inference frames have only id/title/authors/venue/year/doi, never target columns.
LogisticRegression balanced, C=.4 text/.2 embedding, max_iter=1000, fold seed;
RidgeCV original 20-alpha grids logspace(0,2.5) text / (.5,3) embeddings.
Domain weights multiply logistic sample weights (class_weight remains balanced),
and ridge sample weights are (1+3*gain)*domain_weight. The frozen probe is unchanged.
All RidgeCV alpha choices, including the probe, use only current training data
(default internal generalized leave-one-out); no outer score selects anything.
The frozen upstream feature recipe is not refit inside that internal analytic
LOO, matching V6; this is not a claim of inner-OOF author encodings. All upstream
features ARE refit inside each outer/stress training split.

## Fixed label-free weighting

Only the current held-out non-ICLP rows' unlabeled venue/year/cached embeddings
are the target. Never the actual Test.csv, other validation folds, target labels,
worth, gains, or predictions. Source metadata is limited to the same fields.
DROP_ICLP has unit eligible weights. VENUE uses smoothed categorical ratios
[(target_count+1)/(target_n+K)] / [(source_count+1)/(source_n+K)], K=number
of eligible source venues. A target venue absent from source is a support failure.
PRIMARY multiplies these ratios by within-venue density odds. Each venue gets a
fixed balanced LogisticRegression(C=.1,max_iter=1000,random_state=440), source=0,
target=1, on year=(year-2016)/10 and 16 random projections of each L2-normalized
cached embedding (Gaussian projection, seed 440, scale 1/sqrt(16)); no learned
projection, bandwidth, standardization, or outcome-dependent tuning. Balanced
domain priors make p/(1-p) a density ratio. p clipped [1e-6,1-1e-6]. If a source
venue has no target rows, its conditional odds are 1 (venue smoothing alone).
Ratios are clipped [.25,4], then normalized to mean 1 over eligible source.
Clipping is before normalization; final bounds can differ. REF also has mean 1.
ESS=(sum w)^2/sum(w^2) must be >= .5*eligible_n in EVERY arm/fold/stress.
Failure stops the whole run before that fold's supervised fits, saves a blocker,
and cannot be repaired by changing clipping, algorithms, or omitting the split.

## Paired evaluation

Main: seeds 42,123,2026, 5-fold StratifiedKFold on venue_label, original row order.
All arms share folds. Preserve every row's id/fold/seed/arm/branch worth and gain.
Fuse branches .25/.25/.50 separately for worth/gain; pool raw per-row predictions
over seeds FIRST, then threshold worth>=.42, rank max(gain,.0001), zero titles
matching proceeding|preface|front\\s*matters?|table of contents (case insensitive).
Serialize priorities with Python format(value,'.6f'), read numeric values back,
then score only non-ICLP: priority descending, id as TEXT ascending. Q is discounted
linear rating gain / sum discounts, R is selected relevant / all relevant, Score
is 2QR/(Q+R), discount=1/log2(rank+1). Empty selections/relevance give zero.
Masks may differ between arms. No threshold tuning.

Full PRIMARY-vs-REF efficacy gates: pooled delta Score>=.003, delta Q>0,
delta R>=-.005; all three seed Score deltas>=0 and at least two strictly>0;
1000 paired without-replacement venue-quota samples (cav110/lics94/kr75/lpnmr19,
298 rows, RNG 2026), strict-positive winrate>=.85 and delta fifth percentile>=0.
Rescore each sample from rank one. Same draws for every comparison. PRIMARY
must additionally strictly beat VENUE pooled Score for a detailed-adaptation
interpretation. Report all arms regardless; never promote controls after seeing
outcomes. Quota gates apply to main only; stress has its own gates below.

## Stress, fixed before results

Duplicate stress: normalize title to lowercase ASCII alphanumeric tokens and DOI
to stripped lowercase without https://doi.org/ prefix. Union rows with identical
nonempty DOI, identical nonempty normalized title, or title character-trigram-set
Jaccard>=.85 (at least 12 normalized characters each). Transitive components stay
together. Sort groups by descending size then seeded SHA256(seed:min text id),
assign each to currently least populated of 5 folds (lowest fold breaks ties).
Repeat seeds 42,123,2026. This is deliberately label-free grouping/allocation.

Year stress: sorted unique observed years split by numpy.array_split into five
contiguous blocks; hold out each block, train on all other years (not forward
forecasting). Same blocks across seeds; seed still controls supervised fits.
REF and all three arms refit from scratch in every stress fold. Both stresses
must have pooled PRIMARY-REF Score delta>=0; year stress delta Q must stay >0
(the main positive-Q sign must not be lost). No pooled stress is replaced by a
main prediction rescore. Any support/ESS/incomplete failure blocks a full PASS.

## Verification and execution

Run from repository root, existing installed CPU environment only:
`python -B -m pytest -q experiments/44_domain_reweighting`
`python -B experiments/44_domain_reweighting/run_44.py`
`python -B experiments/44_domain_reweighting/verify_44.py <run_directory>`
Independent scalar scorer has no training/weighting imports; verifier rebuilds
folds, groups, masks, input/source hashes, serialization, metrics, draws and gates.
An evidence-integrity PASS is distinct from experimental efficacy PASS.
Cache row alignment follows the frozen positional contract and is checked against
train row count/dimensions/finite values. Cache files lack independent ID manifests:
hashes freeze their identity, not an unprovable production provenance guarantee.
Compare only same-run arms; do not use historical production/cached scores as REF.
