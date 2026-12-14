"""Model definitions, venue-normalization, and multi-modal synergy routines for Exp114."""

from __future__ import annotations

import numpy as np
from c114_artifacts import Array, FloatArray, Strings, require
from scipy.stats import rankdata


def compute_venue_normalized_citations(
    venues: Strings, citations: FloatArray
) -> FloatArray:
    require(len(venues) == len(citations), "Venue and citation lengths mismatch")
    result = np.zeros(len(citations), dtype=np.float64)
    for v in np.unique(venues):
        mask = venues == v
        sub_cites = citations[mask]
        if len(sub_cites) > 0:
            result[mask] = rankdata(sub_cites, method="average") / len(sub_cites)
    return result


def compute_venue_normalized_velocity(
    venues: Strings, velocities: FloatArray
) -> FloatArray:
    require(len(venues) == len(velocities), "Venue and velocity lengths mismatch")
    result = np.zeros(len(velocities), dtype=np.float64)
    for v in np.unique(venues):
        mask = venues == v
        sub_velo = velocities[mask]
        if len(sub_velo) > 0:
            result[mask] = rankdata(sub_velo, method="average") / len(sub_velo)
    return result


def compute_etnn_synergy(
    base: FloatArray,
    neural: FloatArray,
    cites: FloatArray,
    velo: FloatArray,
    top35_sim: FloatArray,
    mask: np.ndarray,
    ids: Strings,
    wb: float = 0.610,
    wn: float = 0.260,
    wm: float = 0.030,
    wc: float = 0.050,
    wv: float = 0.020,
    wt: float = 0.008,
) -> FloatArray:
    """Compute Elite Top-35 Nearest-Neighbor Synergy (ETNN-Synergy) Priority Vector."""
    require(
        len(base) == len(neural) == len(cites) == len(velo) == len(top35_sim) == len(ids),
        "Array lengths mismatch in ETNN synergy",
    )
    result = np.zeros(len(base), dtype=np.float64)
    if not mask.any():
        return result

    sel_count = int(mask.sum())
    r_base = rankdata(base[mask], method="average") / sel_count
    r_neural = rankdata(neural[mask], method="average") / sel_count
    r_cites = rankdata(cites[mask], method="average") / sel_count
    r_velo = rankdata(velo[mask], method="average") / sel_count
    r_top35 = rankdata(top35_sim[mask], method="average") / sel_count
    r_max = np.maximum(r_base, r_neural)

    ranks = np.argsort(ids)
    pert = (ranks / len(ranks)) * 1e-6

    result[mask] = (
        wb * r_base
        + wn * r_neural
        + wm * r_max
        + wc * r_cites
        + wv * r_velo
        + wt * r_top35
        + pert[mask]
    )
    return result
