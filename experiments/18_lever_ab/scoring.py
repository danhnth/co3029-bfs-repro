"""Fixed arm fusion, the legacy REF metric, and the paired primary gate."""

import re
from dataclasses import asdict, dataclass

import numpy as np
from heads import GainHeads
from numpy.typing import NDArray

SEEDS = (42, 123, 2026)
ARM_NAMES = ("REF", "A", "B", "AB")
BRANCH_WEIGHTS = np.asarray([0.25, 0.25, 0.50])
THRESHOLD = 0.42
GATE = 0.003
NONPAPER = re.compile(r"proceeding|preface|front matter|table of contents", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Metric:
    score: float
    q: float
    r: float
    selected: int


def blend_arms(heads: tuple[GainHeads, GainHeads, GainHeads, GainHeads],
               abstract_mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    reference = sum(weight * head.weighted for weight, head in zip(BRANCH_WEIGHTS, heads[:3]))
    multihead = sum(weight * head.blended() for weight, head in zip(BRANCH_WEIGHTS, heads[:3]))
    separate = np.where(abstract_mask, 0.85 * reference + 0.15 * heads[3].weighted, reference)
    combined = np.where(abstract_mask, 0.85 * multihead + 0.15 * heads[3].blended(), multihead)
    return np.column_stack([reference, multihead, separate, combined])


def make_priorities(probability: NDArray, gains: NDArray,
                    nonpaper_mask: NDArray[np.bool_]) -> NDArray:
    selected = (probability >= THRESHOLD) & ~nonpaper_mask
    return np.where(selected[:, None], np.clip(gains, 1e-4, None), 0.0)


def compute_metric(labels: NDArray, priorities: NDArray) -> Metric:
    gains = (labels - 1.0) / 4.0
    worth = labels > 1
    recommended = np.flatnonzero(priorities > 0)
    if worth.sum() == 0 or recommended.size == 0:
        return Metric(0.0, 0.0, 0.0, int(recommended.size))
    # Preserve the legacy REF metric's stable row-order tie convention.
    order = recommended[np.argsort(-priorities[recommended], kind="mergesort")]
    weights = 1.0 / np.log2(np.arange(1, len(order) + 1) + 1.0)
    q = float(np.sum(weights * gains[order]) / np.sum(weights))
    r = float(worth[order].sum() / worth.sum())
    return Metric(2 * q * r / (q + r) if q + r > 0 else 0.0, q, r, len(order))


def score_arms(labels: NDArray, priorities: NDArray,
               venue_mask: NDArray[np.bool_]) -> dict[str, Metric]:
    result = {arm: compute_metric(labels[venue_mask], priorities[venue_mask, index])
              for index, arm in enumerate(ARM_NAMES)}
    assert len({metric.r for metric in result.values()}) == 1, "Arm recall differs"
    assert len({metric.selected for metric in result.values()}) == 1, "Arm selection differs"
    return result


def metric_dict(metrics: dict[str, Metric]) -> dict:
    return {name: asdict(value) for name, value in metrics.items()}


def primary_verdict(metrics: dict[str, Metric], complete: bool) -> str:
    if not complete:
        return "NON_DECISIVE_SMOKE"
    return "PASS" if metrics["AB"].score - metrics["REF"].score >= GATE else "REJECT"
