"""Independent scalar scorer: imports no model, input loader or weighting code."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from c44_contract import ARMS, FloatArray, Json, Rows, require


@dataclass(frozen=True, slots=True)
class Metric:
    score: float
    q: float
    r: float
    selected: int


def metric(rows: Rows, priorities: FloatArray) -> Metric:
    order = sorted((i for i, value in enumerate(priorities) if value > 0),
                   key=lambda i: (-float(priorities[i]), str(rows.ids[i])))
    discounts = [1 / np.log2(rank+2) for rank in range(len(order))]
    q = (sum(w*(int(rows.labels[i])-1)/4 for i, w in zip(order, discounts, strict=True))
         / sum(discounts)) if order else 0.
    relevant = int(np.count_nonzero(rows.labels > 1))
    r = sum(int(rows.labels[i] > 1) for i in order) / relevant if relevant else 0.
    return Metric(float(2*q*r/(q+r)) if q+r else 0., float(q), float(r), len(order))


def serialized_priorities(p: FloatArray, g: FloatArray, nonpaper: np.ndarray) -> FloatArray:
    worth, gain = p @ np.asarray([.25, .25, .5]), g @ np.asarray([.25, .25, .5])
    values = np.where((worth >= .42) & ~nonpaper[:, None], np.maximum(gain, .0001), 0.)
    return np.asarray([float(format(float(value), ".6f")) for value in values.flat]).reshape(values.shape)


def quota_samples(venues: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(2026)
    quotas = (("cav", 110), ("lics", 94), ("kr", 75), ("lpnmr", 19))
    require(all(np.count_nonzero(venues == venue) >= size for venue, size in quotas),
            "Insufficient venue population for quota samples")
    return np.asarray([np.sort(np.concatenate([
        rng.choice(np.flatnonzero(venues == venue), size, replace=False)
        for venue, size in quotas])) for _ in range(1000)])


def efficacy(delta: Metric, seeds: list[float], samples: FloatArray) -> dict[str, bool]:
    return {"score": delta.score >= .003, "q": delta.q > 0, "r": delta.r >= -.005,
            "seeds": len(seeds) == 3 and min(seeds) >= 0 and sum(x > 0 for x in seeds) >= 2,
            "quota_winrate": float(np.mean(samples > 0)) >= .85,
            "quota_p05": float(np.percentile(samples, 5)) >= 0}


def stress_gates(deltas: dict[str, Metric]) -> dict[str, bool]:
    return {"duplicate_score": deltas["duplicate"].score >= 0,
            "year_score": deltas["year"].score >= 0, "year_q": deltas["year"].q > 0}


def evaluate(rows: Rows, raw: tuple[FloatArray, FloatArray], main: bool) -> dict[str, Json]:
    p, g = raw
    pooled = serialized_priorities(p.mean(axis=0), g.mean(axis=0), rows.nonpaper)
    seed_values = [serialized_priorities(a, b, rows.nonpaper) for a, b in zip(p, g, strict=True)]
    index = np.flatnonzero(rows.venues != "iclp")
    subset = rows.take(index)
    metrics = [metric(subset, pooled[index, arm]) for arm in range(4)]
    seeds = [[metric(subset, values[index, arm]) for arm in range(4)] for values in seed_values]
    report: dict[str, Json] = {
        "pooled": {arm: asdict(value) for arm, value in zip(ARMS, metrics, strict=True)},
        "seeds": [{arm: asdict(value) for arm, value in zip(ARMS, values, strict=True)} for values in seeds],
        "delta_primary_ref": asdict(Metric(metrics[3].score-metrics[0].score,
            metrics[3].q-metrics[0].q, metrics[3].r-metrics[0].r, metrics[3].selected-metrics[0].selected)),
        "detailed_adaptation": metrics[3].score > metrics[2].score}
    if main:
        samples = quota_samples(rows.venues)
        draws = np.asarray([[metric(rows.take(index), pooled[index, arm]).score
                             for arm in range(4)] for index in samples])
        deltas = draws[:, 3] - draws[:, 0]
        delta = Metric(metrics[3].score-metrics[0].score, metrics[3].q-metrics[0].q,
                       metrics[3].r-metrics[0].r, 0)
        gates = efficacy(delta, [values[3].score-values[0].score for values in seeds], deltas)
        report.update(gates=gates, quota_winrate=float(np.mean(deltas > 0)),
                      quota_p05=float(np.percentile(deltas, 5)), quota_median=float(np.median(deltas)))
    return report
