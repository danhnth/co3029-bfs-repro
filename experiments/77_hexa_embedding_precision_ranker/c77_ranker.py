"""
c77_ranker.py: Model and feature extraction for Experiment 77.

Hexa-Embedding 4,480-Dimensional Foundation Dense Space & Precision Pruning Ranker.

Features:
1. Unified 4480-Dimensional Foundation Dense Ridge:
   - Concatenates 6 dense embedding families:
     X_concat = [SciBERT (768), MiniLM (384), SPECTER (768), SPECTER2 (768), MPNet (768), BGE-Large (1024)] (4,480-d).
   - Unified L2 regularized Ridge regression (alpha = 8.0) with sample weighting
     w = 1.0 + 3.0 * y_train.
2. Hexa-View Venue Prototype Margins (tau = 0.0):
   - Unconstrained cosine projection onto intra-venue (Label 5 vs Label 1) empirical centroids
     for SciBERT, MiniLM, SPECTER, SPECTER2, MPNet, and BGE-Large:
     [m_sci, m_mini, m_spec, m_spec2, m_mpnet, m_bge].
3. Lexical Sublinear TF-IDF Ridge Proxy (alpha = 15.0):
   - 1-2 gram TF-IDF with sublinear term frequency scaling and Ridge regression
     with sample weighting w = 1.0 + 3.0 * y_train.
4. Monotone Gradient Boosted Decision Tree (LightGBM Regression L2):
   - Strict ordinal regression objective ('regression', 'l2') over entire dataset.
   - 12 features: [g_cat, p_worth, m_sci, m_mini, m_spec, m_spec2, m_mpnet, m_bge, g_tf, g_cat, syn_len, syn_colon].
   - Non-decreasing monotonic constraints (+1) on all 10 gain and margin features:
     [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0].
5. Continuous Decoupled Foundation Blending:
   - Linear proxy fusion (re-anchored toward higher foundation representation firepower):
     g_lin = 0.35 * g_ref + 0.15 * g_tf + 0.50 * g_cat
   - Final priority fusion:
     g_final = (1.0 - 0.18) * g_lin + 0.18 * norm(p_lgb)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import lightgbm as lgb
import numpy as np


@dataclass(frozen=True, slots=True)
class RankerConfig:
    learning_rate: float = 0.05
    num_leaves: int = 8
    max_depth: int = 3
    min_child_samples: int = 25
    num_boost_round: int = 35
    reg_alpha: float = 0.2
    reg_lambda: float = 2.0
    blend_alpha: float = 0.18   # Monotone GBDT regression blend weight
    w_tfidf: float = 0.15       # Lexical TF-IDF weight in linear proxy
    w_cat: float = 0.50         # 4480-d Foundation Ridge weight in linear proxy
    w_ref: float = 0.35         # Base multi-embedding reference weight (1.0 - 0.15 - 0.50)
    alpha_cat: float = 8.0      # Regularization parameter for unified 4480-d Ridge
    tau: float = 0.0            # Unconstrained venue prototype margins


def compute_venue_prototype_margins(
    tr_emb: np.ndarray,
    eval_emb: np.ndarray,
    tr_labels: np.ndarray,
    tr_venues: np.ndarray,
    eval_venues: np.ndarray,
    tau: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute venue-conditioned semantic prototype margins.
    Each paper's embedding is projected onto its own venue's (Label 5 vs Label 1) direction.
    When tau = 0.0, exact empirical venue prototypes are used without shrinkage.
    """
    m5_glob = tr_emb[tr_labels == 5].mean(axis=0)
    m1_glob = tr_emb[tr_labels == 1].mean(axis=0)

    unique_venues = np.unique(tr_venues)
    venue_m5 = {}
    venue_m1 = {}
    for v in unique_venues:
        mask5 = (tr_venues == v) & (tr_labels == 5)
        mask1 = (tr_venues == v) & (tr_labels == 1)
        n5 = mask5.sum()
        n1 = mask1.sum()

        m5_v = tr_emb[mask5].mean(axis=0) if n5 > 0 else m5_glob
        m1_v = tr_emb[mask1].mean(axis=0) if n1 > 0 else m1_glob

        if tau > 0.0:
            venue_m5[v] = (n5 * m5_v + tau * m5_glob) / (n5 + tau)
            venue_m1[v] = (n1 * m1_v + tau * m1_glob) / (n1 + tau)
        else:
            venue_m5[v] = m5_v
            venue_m1[v] = m1_v

        venue_m5[v] /= (np.linalg.norm(venue_m5[v]) + 1e-9)
        venue_m1[v] /= (np.linalg.norm(venue_m1[v]) + 1e-9)

    margin_tr = np.empty(len(tr_emb), dtype=np.float64)
    for i in range(len(tr_emb)):
        v = tr_venues[i]
        c5 = np.dot(tr_emb[i], venue_m5.get(v, m5_glob))
        c1 = np.dot(tr_emb[i], venue_m1.get(v, m1_glob))
        margin_tr[i] = c5 - c1

    margin_ev = np.empty(len(eval_emb), dtype=np.float64)
    for i in range(len(eval_emb)):
        v = eval_venues[i]
        c5 = np.dot(eval_emb[i], venue_m5.get(v, m5_glob))
        c1 = np.dot(eval_emb[i], venue_m1.get(v, m1_glob))
        margin_ev[i] = c5 - c1

    return margin_tr, margin_ev


def fit_monotone_ranker(
    X_tr: np.ndarray,
    gain_tr: np.ndarray,
    X_val: np.ndarray,
    cfg: RankerConfig,
    seed: int,
) -> np.ndarray:
    """Train LightGBM Monotone Regression L2 with 10 non-decreasing constraints."""
    dtrain = lgb.Dataset(X_tr, label=gain_tr, weight=1.0 + 2.0 * gain_tr)
    params = {
        "objective": "regression",
        "metric": "l2",
        "learning_rate": cfg.learning_rate,
        "max_depth": cfg.max_depth,
        "num_leaves": cfg.num_leaves,
        "min_child_samples": cfg.min_child_samples,
        "reg_alpha": cfg.reg_alpha,
        "reg_lambda": cfg.reg_lambda,
        "monotone_constraints": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        "verbose": -1,
        "seed": seed,
    }
    model = lgb.train(params, dtrain, num_boost_round=cfg.num_boost_round)
    return model.predict(X_val)
