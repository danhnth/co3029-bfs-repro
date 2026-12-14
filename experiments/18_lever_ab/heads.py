"""Fixed gain heads, preserving REF's probability and weighted-gain estimators."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from reference import FeaturePair, title_vectorizer
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression, RidgeCV


@dataclass(frozen=True, slots=True)
class HeadSettings:
    c: float
    seed: int
    alphas: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class GainHeads:
    weighted: NDArray[np.float64]
    unweighted: NDArray[np.float64]
    ordinal: NDArray[np.float64]

    def blended(self) -> NDArray[np.float64]:
        return 0.50 * self.weighted + 0.25 * self.unweighted + 0.25 * self.ordinal


def ordinal_gain(probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.minimum.accumulate(probabilities, axis=1).sum(axis=1) / 4.0


def fit_probability(features: FeaturePair, labels: NDArray, settings: HeadSettings) -> NDArray:
    classifier = LogisticRegression(C=settings.c, class_weight="balanced", max_iter=1000,
                                    random_state=settings.seed).fit(features.train, labels > 1)
    return classifier.predict_proba(features.validation)[:, 1]


def fit_gain(features: FeaturePair, labels: NDArray, settings: HeadSettings) -> GainHeads:
    gain = (labels - 1.0) / 4.0
    weighted = RidgeCV(alphas=settings.alphas).fit(
        features.train, gain, sample_weight=1.0 + 3.0 * gain)
    weighted_prediction = np.clip(weighted.predict(features.validation), 0, 1)
    unweighted = RidgeCV(alphas=settings.alphas).fit(features.train, gain)
    unweighted_prediction = np.clip(unweighted.predict(features.validation), 0, 1)
    cumulative = []
    for threshold in range(1, 5):
        target = labels > threshold
        assert np.unique(target).size == 2, "Ordinal head requires both classes"
        classifier = LogisticRegression(C=settings.c, class_weight="balanced", max_iter=1000,
                                        random_state=settings.seed).fit(features.train, target)
        cumulative.append(classifier.predict_proba(features.validation)[:, 1])
    return GainHeads(weighted_prediction, unweighted_prediction,
                     ordinal_gain(np.column_stack(cumulative)))


def fit_abstract_gain(features: FeaturePair, abstracts: tuple[NDArray, NDArray],
                      target: tuple[NDArray, int]) -> GainHeads:
    train_abstracts, validation_abstracts = abstracts
    train_mask = np.char.str_len(train_abstracts) > 0
    validation_mask = np.char.str_len(validation_abstracts) > 0
    labels, seed = target
    vectorizer = title_vectorizer()
    train_text = vectorizer.fit_transform(train_abstracts[train_mask])
    validation_text = vectorizer.transform(validation_abstracts[validation_mask])
    pair = FeaturePair(hstack([train_text, features.train[train_mask]]).tocsr(),
                       hstack([validation_text, features.validation[validation_mask]]).tocsr())
    predictions = fit_gain(pair, labels[train_mask],
                           HeadSettings(0.4, seed, np.logspace(0, 2.5, 20)))
    columns = []
    for values in (predictions.weighted, predictions.unweighted, predictions.ordinal):
        column = np.zeros(len(validation_abstracts))
        column[validation_mask] = values
        columns.append(column)
    return GainHeads(*columns)
