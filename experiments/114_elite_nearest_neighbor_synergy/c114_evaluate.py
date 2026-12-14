"""Evaluation module, ranking arms, and 1,000 quota bootstrap draws for Exp114."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from c114_artifacts import (
    Array,
    Bootstrap,
    FloatArray,
    IntArray,
    Metric,
    Population,
    require,
)
from c114_model import (
    compute_etnn_synergy,
    compute_venue_normalized_citations,
    compute_venue_normalized_velocity,
)

LOCKS: Final = ("1281", "1082", "1083", "1185", "1207", "1305", "1343", "1393")


@dataclass(frozen=True, slots=True)
class Evaluation:
    metrics: dict[str, dict[str, Metric]]
    bootstrap: dict[str, dict[str, dict[str, Bootstrap]]]
    gates: dict[str, bool]
    arrays: dict[str, Array]


def arms(values: dict[str, Array], split: str) -> dict[str, FloatArray]:
    base, neural = (
        values[f"{name}_{split}"] for name in ("base80", "neural")
    )
    mask = values[f"mask_{split}"].astype(bool)
    venues = values["venues_test" if split == "test" else "venues_eval"]
    citations = values["citation_raw_test" if split == "test" else "citation_raw_eval"]
    velocities = values["velocity_raw_test" if split == "test" else "velocity_raw_eval"]
    sim_top35 = values[f"sim_top35_{split}"]
    ids = values["test_ids" if split == "test" else "eval_ids"]

    cites_vnorm = compute_venue_normalized_citations(venues, citations)

    weight_configs = {
        "primary": (0.610, 0.260, 0.030, 0.050, 0.020, 0.008),
        "arm2_wt010": (0.610, 0.260, 0.030, 0.050, 0.020, 0.010),
        "arm3_wt006": (0.610, 0.260, 0.030, 0.050, 0.020, 0.006),
        "arm4_wm040": (0.600, 0.260, 0.040, 0.050, 0.020, 0.008),
    }

    result = {}
    for name, (wb, wn, wm, wc, wv, wt) in weight_configs.items():
        prio = compute_etnn_synergy(
            base, neural, cites_vnorm, velocities, sim_top35,
            mask, ids, wb, wn, wm, wc, wv, wt
        )
        result[name] = prio
        require(np.array_equal(prio > 0, mask), f"Positive mask mismatch {name}/{split}")

    result["exp80"] = base
    result["exp98"] = values[f"reference98_{split}"]
    return result


def metric(rows: Population, priority: Array) -> Metric:
    require(len(rows.ids) == len(priority), "Dimension mismatch in metric evaluation")
    selected_mask = priority > 0
    k = int(selected_mask.sum())
    if k == 0:
        return Metric(score=0.0, q=0.0, r=0.0, selected=0)

    selected_indices = np.flatnonzero(selected_mask)
    sub_ids = rows.ids[selected_indices]
    sub_pri = priority[selected_indices]
    order = selected_indices[np.lexsort((sub_ids, -sub_pri))]

    weights = 1.0 / np.log2(np.arange(len(order), dtype=np.float64) + 2.0)
    ordered_labels = rows.labels[order]
    gains = (ordered_labels.astype(np.float64) - 1.0) / 4.0
    q = float(np.sum(weights * gains) / np.sum(weights))

    total_relevant = int(np.count_nonzero(rows.labels > 1))
    selected_relevant = int(np.count_nonzero(ordered_labels > 1))
    r = float(selected_relevant / total_relevant) if total_relevant > 0 else 0.0

    return Metric(
        score=2 * q * r / (q + r) if q + r else 0.0, q=q, r=r, selected=len(order)
    )


def quota_samples(venues: Array) -> IntArray:
    rng = np.random.default_rng(2026)
    quotas = (("cav", 110), ("lics", 94), ("kr", 75), ("lpnmr", 19))
    require(
        all(np.count_nonzero(venues == v) >= k for v, k in quotas), "Quota population insufficient"
    )
    return np.asarray(
        [
            np.sort(
                np.concatenate(
                    [
                        rng.choice(np.flatnonzero(venues == v), k, replace=False)
                        for v, k in quotas
                    ]
                )
            )
            for _ in range(1000)
        ],
        dtype=np.int64,
    )


def efficacy(
    metrics: dict[str, dict[str, Metric]],
    bootstrap: dict[str, dict[str, dict[str, Bootstrap]]],
) -> dict[str, bool]:
    gates = {}
    for split, threshold in (("dev", 0.00015), ("conf", 0.00010)):
        score = metrics["primary"][split].score
        gates[f"delta80_{split}"] = (
            score - metrics["exp80"][split].score >= threshold
        )
        gates[f"delta98_{split}"] = score > metrics["exp98"][split].score
        for ref, rate in (("exp80", 0.80), ("exp98", 0.60)):
            gates[f"winrate_{ref}_{split}"] = (
                bootstrap["primary"][split][f"vs_{ref}"].winrate >= rate
            )
    return gates


def evaluate(rows: Population, values: dict[str, Array]) -> Evaluation:
    draws = quota_samples(rows.venues)
    arrays: dict[str, Array] = {"eval_ids": rows.ids, "quota_indices": draws}
    metrics: dict[str, dict[str, Metric]] = {}
    bootstrap: dict[str, dict[str, dict[str, Bootstrap]]] = {}
    for split in ("dev", "conf"):
        variants = arms(values, split)
        scores = {}
        for name, score in variants.items():
            arrays[f"{name}_{split}"] = score
            metrics.setdefault(name, {})[split] = metric(rows, score)
            require(
                metrics[name][split].r == metric(rows, variants["exp80"]).r,
                f"Recall changed for {name}/{split}",
            )
            samples = []
            for draw in draws:
                sub_pop = Population(rows.ids[draw], rows.labels[draw], rows.venues[draw])
                samples.append(metric(sub_pop, score[draw]).score)
            scores[name] = np.asarray(samples, dtype=np.float64)

        for name in variants:
            if name in ("exp80", "exp98"):
                continue
            for ref in ("exp80", "exp98"):
                deltas = scores[name] - scores[ref]
                bootstrap.setdefault(name, {}).setdefault(split, {})[f"vs_{ref}"] = (
                    Bootstrap(
                        winrate=float(np.mean(deltas > 0)),
                        median_delta=float(np.median(deltas)),
                        p05=float(np.percentile(deltas, 5)),
                        p95=float(np.percentile(deltas, 95)),
                    )
                )

    test_variants = arms(values, "test")
    for name, score in test_variants.items():
        arrays[f"{name}_test"] = score
        require(
            int((score > 0).sum()) == 369,
            f"Test positive count mismatch for {name}",
        )
        pos = score[score > 0]
        require(len(np.unique(pos)) == len(pos) == 369, f"Tie detected on test for {name}")

    return Evaluation(
        metrics=metrics,
        bootstrap=bootstrap,
        gates=efficacy(metrics, bootstrap),
        arrays=arrays,
    )
