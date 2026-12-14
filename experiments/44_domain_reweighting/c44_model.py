"""Fold-local frozen feature recipe with domain-weighted worth/gain heads."""
from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

import numpy as np
from c44_contract import FloatArray, IntArray, require
from c44_inputs import COLUMNS, Dataset, reference
from c44_weights import Arm, Weights, domain_weights
from sklearn.linear_model import LogisticRegression, RidgeCV


@dataclass(frozen=True, slots=True)
class Fold:
    training: IntArray
    validation: IntArray
    seed: int


@dataclass(frozen=True, slots=True)
class HeadTraining:
    labels: IntArray
    weights: FloatArray
    seed: int


def fit_branch(pair: reference.FeaturePair, training: HeadTraining,
               text: bool) -> tuple[FloatArray, FloatArray]:
    gain = (training.labels - 1.) / 4
    classifier = LogisticRegression(C=.4 if text else .2, class_weight="balanced",
                                    max_iter=1000, random_state=training.seed)
    classifier.fit(pair.train, training.labels > 1, sample_weight=training.weights)
    ridge = RidgeCV(alphas=np.logspace(0, 2.5, 20) if text else np.logspace(.5, 3, 20))
    ridge.fit(pair.train, gain, sample_weight=(1+3*gain)*training.weights)
    return (np.asarray(classifier.predict_proba(pair.validation)[:, 1]),
            np.asarray(np.clip(ridge.predict(pair.validation), 0, 1)))


def prepare_weights(data: Dataset, fold: Fold, arm: Arm) -> tuple[IntArray, Weights]:
    training = fold.training
    match arm:
        case "REF":
            pass
        case "DROP_ICLP" | "VENUE" | "PRIMARY":
            training = training[data.rows.venues[training] != "iclp"]
        case unreachable:
            assert_never(unreachable)
    target = fold.validation[data.rows.venues[fold.validation] != "iclp"]
    return training, domain_weights(data.metadata.take(training), data.metadata.take(target), arm)


def predict_fold(data: Dataset, fold: Fold,
                 weighted: tuple[IntArray, Weights]) -> tuple[FloatArray, FloatArray]:
    training, weights = weighted
    validation = fold.validation
    frames = (data.frame.iloc[training], data.frame.iloc[validation][list(COLUMNS)])
    pairs = tuple(reference.FeaturePair(matrix[training], matrix[validation])
                  for matrix in (data.metadata.scibert, data.metadata.minilm))
    features = reference.build_features(frames, (pairs[0], pairs[1]))
    settings = HeadTraining(data.rows.labels[training], weights.values, fold.seed)
    output = [fit_branch(pair, settings, branch == 0)
              for branch, pair in enumerate(features.branches)]
    p, g = np.column_stack([x[0] for x in output]), np.column_stack([x[1] for x in output])
    require(bool(np.isfinite(p).all() and np.isfinite(g).all()), "Nonfinite head outputs")
    return p, g
