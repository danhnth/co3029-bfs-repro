from __future__ import annotations

from dataclasses import replace
from typing import Literal, assert_never

import numpy as np
import pytest
from c44_contract import EvidenceError, Metadata, Rows
from c44_evaluate import (
    Metric,
    efficacy,
    metric,
    quota_samples,
    serialized_priorities,
    stress_gates,
)
from c44_inputs import Dataset, reference
from c44_model import Fold, HeadTraining, fit_branch, predict_fold, prepare_weights
from c44_splits import duplicate_groups, group_folds, year_folds
from c44_weights import coordinates, domain_weights, normalize_weights
from threadpoolctl import threadpool_limits


def metadata(size: int = 40) -> Metadata:
    rng = np.random.default_rng(1)
    return Metadata(np.resize(["cav", "lics"], size), np.resize([2016, 2020, 2025], size),
                    rng.normal(size=(size, 8)), rng.normal(size=(size, 4)))


def test_venue_weights_shift_mass_when_target_mixture_changes() -> None:
    # Given
    source = metadata()
    target = replace(metadata(20), venues=np.asarray(["cav"]*18+["lics"]*2))
    # When
    weights = domain_weights(source, target, "VENUE")
    # Then
    assert weights.values[source.venues == "cav"].mean() > weights.values[source.venues == "lics"].mean()
    assert weights.values.mean() == pytest.approx(1)
    assert weights.ess >= .5*len(source.venues)


def test_primary_changes_weights_when_only_year_and_embeddings_change() -> None:
    # Given
    source, target = metadata(), metadata(20)
    shifted = replace(target, years=target.years+10, scibert=-target.scibert)
    # When
    first, second = (domain_weights(source, x, "PRIMARY").values for x in (target, shifted))
    # Then
    assert not np.allclose(first, second)


def test_clipping_precedes_normalization_when_ratios_are_extreme() -> None:
    # Given
    ratios = np.asarray([0.001, 1., 100.])
    # When
    weights = normalize_weights(ratios)
    # Then
    np.testing.assert_allclose(weights.values, np.asarray([.25, 1., 4.])/1.75)


def test_ess_stops_when_clipped_weights_concentrate() -> None:
    # Given
    ratios = np.r_[np.full(90, .25), np.full(10, 4.)]
    # When / Then
    with pytest.raises(EvidenceError, match="ESS stop"):
        normalize_weights(ratios)


def test_projection_is_query_independent_when_target_rows_are_appended() -> None:
    # Given
    meta = metadata()
    # When
    prefix = coordinates(meta.take(np.arange(5)))
    # Then
    np.testing.assert_allclose(prefix, coordinates(meta)[:5], atol=1e-15)


def test_target_boundary_rejects_iclp_when_present() -> None:
    # Given
    target = replace(metadata(2), venues=np.asarray(["iclp", "cav"]))
    # When / Then
    with pytest.raises(EvidenceError, match="Target boundary"):
        domain_weights(metadata(), target, "PRIMARY")


@pytest.fixture
def synthetic() -> Dataset:
    import pandas as pd  # noqa: PANDAS_OK - fixture for frozen DataFrame API.
    size = 80
    meta = metadata(size)
    labels = 1+np.arange(size) % 5
    frame = pd.DataFrame({"id": np.arange(size).astype(str), "label": labels,
        "worth": labels > 1, "gain": (labels-1)/4,
        "title": [f"logic verification symbolic method group {i%7}" for i in range(size)],
        "authors": [f"Alice {i%4}; Bob {i%6}" for i in range(size)],
        "venue": meta.venues, "year": meta.years, "doi": [""]*size})
    return Dataset(frame, Rows(frame["id"].to_numpy(), labels, meta.venues, np.zeros(size, dtype=bool)), meta)


def test_holdout_labels_cannot_change_weights_or_predictions_when_poisoned(synthetic: Dataset) -> None:
    # Given
    fold = Fold(np.arange(10, 80), np.arange(10), 42)
    poisoned = synthetic.frame.copy()
    poisoned.loc[:9, ["label", "gain"]] = -999
    poisoned.loc[:9, "worth"] = ~poisoned.loc[:9, "worth"]
    changed = replace(synthetic, frame=poisoned,
                      rows=replace(synthetic.rows, labels=np.r_[np.full(10, 999), synthetic.rows.labels[10:]]))
    # When
    with threadpool_limits(limits=2):
        a = prepare_weights(synthetic, fold, "PRIMARY")
        b = prepare_weights(changed, fold, "PRIMARY")
        original = predict_fold(synthetic, fold, a)
        perturbed = predict_fold(changed, fold, b)
    # Then
    np.testing.assert_array_equal(a[1].values, b[1].values)
    for left, right in zip(original, perturbed, strict=True):
        np.testing.assert_array_equal(left, right)


def test_weighted_heads_change_when_source_weights_change() -> None:
    # Given
    x = np.linspace(-1, 1, 40)[:, None]
    labels = np.resize([1, 2, 5, 1], 40)
    pair = reference.FeaturePair(x, x[:5])
    # When
    with threadpool_limits(limits=2):
        first = fit_branch(pair, HeadTraining(labels, np.ones(40), 42), True)
        second = fit_branch(pair, HeadTraining(labels, np.where(labels == 5, 4., .5), 42), True)
    # Then
    assert all(not np.allclose(a, b) for a, b in zip(first, second, strict=True))


def test_serialization_and_text_ties_when_gain_differs_below_precision() -> None:
    # Given
    rows = Rows(np.asarray(["2", "10"]), np.asarray([1, 5]), np.repeat("cav", 2), np.zeros(2, bool))
    p, g = np.ones((2, 4, 3)), np.full((2, 4, 3), .5000001)
    g[0] = .5000002
    # When
    values = serialized_priorities(p, g, rows.nonpaper)
    score = metric(rows, values[:, 0])
    # Then
    assert values[0, 0] == values[1, 0] == .5
    assert score.q == pytest.approx(1/(1+1/np.log2(3)))
    assert score.r == 1
    assert score.score == pytest.approx(2*score.q/(score.q+1))


def test_threshold_and_nonpaper_rule_when_exact_boundary_selected() -> None:
    # Given
    p, g = np.full((3, 4, 3), .42), np.zeros((3, 4, 3))
    p[0] = .41
    # When
    values = serialized_priorities(p, g, np.asarray([False, False, True]))
    # Then
    np.testing.assert_array_equal(values[:, 0], [0, .0001, 0])


@pytest.mark.parametrize("change", ["score", "q", "r", "seeds", "wins", "p05"])
def test_each_gate_rejects_when_its_condition_fails(
    change: Literal["score", "q", "r", "seeds", "wins", "p05"],
) -> None:
    # Given
    delta = Metric(.003, .001, -.005, 0)
    seeds, samples = [0., .001, .001], np.ones(1000)*.001
    match change:
        case "score": delta = replace(delta, score=.002999)
        case "q": delta = replace(delta, q=0)
        case "r": delta = replace(delta, r=-.005001)
        case "seeds": seeds = [0., 0., .001]
        case "wins": samples[:151] = 0
        case "p05": samples[:51] = -.001
        case unreachable: assert_never(unreachable)
    # When
    gates = efficacy(delta, seeds, samples)
    # Then
    assert not all(gates.values())


def test_gate_boundaries_pass_when_exactly_met() -> None:
    # Given
    samples = np.r_[np.zeros(150), np.ones(850)*.001]
    # When
    gates = efficacy(Metric(.003, .0001, -.005, 0), [0, .001, .001], samples)
    # Then
    assert all(gates.values())


def test_quota_samples_are_paired_unique_when_population_is_sufficient() -> None:
    # Given
    venues = np.repeat(["cav", "lics", "kr", "lpnmr"], [120, 100, 80, 25])
    # When
    draws = quota_samples(venues)
    # Then
    assert draws.shape == (1000, 298)
    assert np.all(np.diff(draws, axis=1) > 0)
    assert [np.count_nonzero(venues[draws[0]] == v) for v in ("cav", "lics", "kr", "lpnmr")] == [110, 94, 75, 19]
    np.testing.assert_array_equal(draws, quota_samples(venues))


def test_stress_keeps_duplicates_and_years_together_when_metadata_overlaps() -> None:
    # Given
    title = "a long symbolic verification algorithm for distributed programs"
    titles = [title, title+"!", title+"s", "other", "unrelated"]
    # When
    groups = duplicate_groups(titles, ["", "", "", "doi-a", "https://doi.org/doi-a"])
    folds = group_folds(groups, np.arange(5).astype(str))
    years = year_folds(np.repeat(np.arange(2016, 2026), 2))
    # Then
    assert groups[0] == groups[1] == groups[2] and groups[3] == groups[4]
    np.testing.assert_array_equal(folds[:, 0], folds[:, 2])
    assert all(len(set(years[0, i:i+2])) == 1 for i in range(0, 20, 2))
    assert np.all(np.diff(years[0]) >= 0)


def test_year_stress_rejects_when_q_sign_is_lost() -> None:
    # Given
    deltas = {"duplicate": Metric(0, 0, 0, 0), "year": Metric(.001, 0, 0, 0)}
    # When
    gates = stress_gates(deltas)
    # Then
    assert gates == {"duplicate_score": True, "year_score": True, "year_q": False}
