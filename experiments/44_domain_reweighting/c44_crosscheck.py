"""Second metric derivation using vectorized lexicographic ordering and dot products."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from c44_contract import ARMS, FloatArray, Json, Rows, require
from c44_store import Archive


@dataclass(frozen=True, slots=True)
class CheckedMetric:
    score: float
    q: float
    r: float
    selected: int


def vector_metric(rows: Rows, priorities: FloatArray) -> CheckedMetric:
    index = np.lexsort((rows.ids.astype(str), -priorities))
    index = index[priorities[index] > 0]
    count = len(index)
    discounts = 1 / np.log2(np.arange(count, dtype=np.float64)+2)
    q = float(np.dot((rows.labels[index]-1)/4, discounts)/discounts.sum()) if count else 0.
    relevant = np.count_nonzero(rows.labels > 1)
    r = float(np.count_nonzero(rows.labels[index] > 1)/relevant) if relevant else 0.
    score = 2 / (1/q+1/r) if q > 0 and r > 0 else 0.
    return CheckedMetric(score, q, r, count)


def crosscheck(rows: Rows, archive: Archive, report: dict[str, Json]) -> None:
    arrays = archive.arrays
    index = np.flatnonzero(rows.venues != "iclp")
    subset = rows.take(index)
    values = [arrays["pooled"], *arrays["priorities"]]
    metrics = [report["pooled"], *report["seeds"]]
    for priorities, expected in zip(values, metrics, strict=True):
        for arm, name in enumerate(ARMS):
            actual = vector_metric(subset, priorities[index, arm])
            saved = expected[name]
            require(actual.selected == saved["selected"], "Second scorer selection mismatch")
            require(all(abs(getattr(actual, key)-saved[key]) < 1e-12 for key in ("score", "q", "r")),
                    "Second scorer metric mismatch")
    if "quota_winrate" in report:
        rng = np.random.default_rng(2026)
        deltas = []
        for _ in range(1000):
            draw = np.concatenate([rng.choice(np.flatnonzero(rows.venues == venue), size, replace=False)
                                   for venue, size in (("cav", 110), ("lics", 94), ("kr", 75), ("lpnmr", 19))])
            sampled = rows.take(draw)
            primary = vector_metric(sampled, arrays["pooled"][draw, 3]).score
            reference = vector_metric(sampled, arrays["pooled"][draw, 0]).score
            deltas.append(primary-reference)
        require(abs(float(np.mean(np.asarray(deltas) > 0))-report["quota_winrate"]) < 1e-12,
                "Second scorer quota winrate mismatch")
        require(abs(float(np.percentile(deltas, 5))-report["quota_p05"]) < 1e-12
                and abs(float(np.median(deltas))-report["quota_median"]) < 1e-12,
                "Second scorer quota summary mismatch")
