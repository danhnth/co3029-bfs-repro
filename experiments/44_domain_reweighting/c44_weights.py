"""Fixed label-free categorical and conditional density-ratio weights."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, assert_never

import numpy as np
from c44_contract import FloatArray, Metadata, require
from sklearn.linear_model import LogisticRegression

Arm = Literal["REF", "DROP_ICLP", "VENUE", "PRIMARY"]


@dataclass(frozen=True, slots=True)
class Weights:
    values: FloatArray
    ess: float
    eligible: int


def normalize_weights(raw: FloatArray) -> Weights:
    require(len(raw) > 0 and bool(np.isfinite(raw).all()) and bool((raw > 0).all()),
            "Invalid eligible weights")
    clipped = np.clip(raw, .25, 4.)
    values = clipped / clipped.mean()
    ess = float(values.sum() ** 2 / (values @ values))
    require(ess >= .5 * len(values), f"ESS stop: {ess:.6f} < {len(values)/2}")
    return Weights(values, ess, len(values))


def coordinates(meta: Metadata) -> FloatArray:
    """Stateless projection; target metadata cannot influence a learned transform."""
    rng = np.random.default_rng(440)
    result = [(meta.years - 2016)[:, None] / 10]
    for matrix in (meta.scibert, meta.minilm):
        unit = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        result.append(unit @ (rng.normal(size=(matrix.shape[1], 16)) / 4))
    return np.column_stack(result)


def domain_weights(source: Metadata, target: Metadata, arm: Arm) -> Weights:
    """Metadata has no label fields; caller already removed ICLP for non-REF."""
    require(len(target.venues) > 0 and bool((target.venues != "iclp").all()), "Target boundary")
    match arm:
        case "REF" | "DROP_ICLP":
            return normalize_weights(np.ones(len(source.venues)))
        case "VENUE" | "PRIMARY":
            require(bool((source.venues != "iclp").all()), "Eligible source boundary")
            venues = np.unique(source.venues)
            require(set(target.venues).issubset(set(venues)), "Target venue lacks source support")
            raw = np.empty(len(source.venues))
            x, z = coordinates(source), coordinates(target)
            for venue in venues:
                left, right = source.venues == venue, target.venues == venue
                ratio = ((right.sum() + 1) / (len(right) + len(venues))
                         / ((left.sum() + 1) / (len(left) + len(venues))))
                odds = np.ones(int(left.sum()))
                match arm:
                    case "VENUE":
                        pass
                    case "PRIMARY":
                        if right.any():
                            domain = LogisticRegression(C=.1, class_weight="balanced", max_iter=1000,
                                                        random_state=440).fit(
                                np.vstack([x[left], z[right]]),
                                np.r_[np.zeros(left.sum()), np.ones(right.sum())])
                            probability = np.clip(domain.predict_proba(x[left])[:, 1], 1e-6, 1-1e-6)
                            odds = probability / (1-probability)
                    case unreachable:
                        assert_never(unreachable)
                raw[left] = ratio * odds
            return normalize_weights(raw)
        case unreachable:
            assert_never(unreachable)
