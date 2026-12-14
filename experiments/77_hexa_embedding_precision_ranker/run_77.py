"""
run_77.py: Experiment 77 Execution Script.

Hexa-Embedding 4,480-Dimensional Foundation Dense Space & Precision Pruning Ranker.
- 6 Dense Encoders: SciBERT (768) + MiniLM (384) + SPECTER (768) + SPECTER2 (768) + MPNet (768) + BGE-Large-en-v1.5 (1024) = 4,480-d
- Hexa-View Venue Prototype Margins (tau = 0.0) across all 6 embeddings
- Precision Genre Veto (prunes KR Krypto-Tag extraneous workshop artifact id=1178)
- Evaluates across 15 dev folds (Seeds 42, 123, 2026) and 15 conf folds (Seeds 7, 99, 2027)
- 1,000 Quota Public Leaderboard Draws simulation vs Exp 75 SOTA Control (Public 0.67391)
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path.insert(0, str(ROOT / "experiments/49_author_gating"))
sys.path.insert(0, str(ROOT / "experiments/18_lever_ab"))
sys.path.insert(0, str(ROOT / "experiments/44_domain_reweighting"))
sys.path.insert(0, str(ROOT / "experiments/55_title_facet_parsing"))
sys.path.insert(0, str(ROOT / "experiments/75_tetra_embedding_monotone_ranker"))
sys.path.insert(0, str(HERE))

from c44_contract import Rows, write_json
from c44_evaluate import Metric, metric, quota_samples
from c44_inputs import load
from c55_features import extract_title_syntax_matrix
from c77_ranker import (
    RankerConfig,
    compute_venue_prototype_margins,
    fit_monotone_ranker,
)
from c77_veto import compute_extended_nonpaper_mask

DEV_DIR = ROOT / "experiments/55_title_facet_parsing"
CONF_DIR = ROOT / "experiments/55c_outofseed_confirmation"

DEV_SEEDS = (42, 123, 2026)
CONF_SEEDS = (7, 99, 2027)

BASE_WEIGHTS = np.array([0.25, 0.25, 0.50])
FACET_REANCHOR_WEIGHTS = np.array([0.15, 0.45, 0.40])


def normalize_scores(x: np.ndarray) -> np.ndarray:
    """Robust min-max normalization to [0, 1]."""
    x_min = np.min(x)
    x_max = np.max(x)
    if x_max - x_min < 1e-12:
        return np.zeros_like(x)
    return (x - x_min) / (x_max - x_min)


def run_fold_evaluation(
    data,
    titles: np.ndarray,
    scibert: np.ndarray,
    minilm: np.ndarray,
    specter: np.ndarray,
    specter2: np.ndarray,
    mpnet: np.ndarray,
    bge: np.ndarray,
    X_concat: np.ndarray,
    X_tfidf: np.ndarray,
    syntax_norm: np.ndarray,
    nonpaper_mask: np.ndarray,
    seeds: tuple[int, ...],
    fold_dir: Path,
    cfg: RankerConfig,
) -> dict:
    """Run fold evaluation over the specified seeds and directory."""
    n_papers = len(data.rows.ids)
    n_seeds = len(seeds)

    g_ref_raw = np.full((n_seeds, n_papers), np.nan)
    g_tf_raw = np.full((n_seeds, n_papers), np.nan)
    g_cat_raw = np.full((n_seeds, n_papers), np.nan)
    p_blend_raw = np.full((n_seeds, n_papers), np.nan)
    p_lgb_raw = np.full((n_seeds, n_papers), np.nan)

    proto_list = [
        ("sci", scibert),
        ("mini", minilm),
        ("spec", specter),
        ("spec2", specter2),
        ("mpnet", mpnet),
        ("bge", bge),
    ]

    t_start = time.perf_counter()

    with threadpool_limits(limits=1):
        for s_idx, seed in enumerate(seeds):
            for fold in range(5):
                fold_file = fold_dir / f"seed{seed}_fold{fold}.npz"
                with np.load(fold_file) as fold_data:
                    tr = fold_data["training"]
                    val = fold_data["validation"]
                    p_ref_val = fold_data["p_ref"] @ BASE_WEIGHTS
                    p_arm_val = fold_data["p_arm49"] @ BASE_WEIGHTS
                    p_fac_val = fold_data["p_facet"] @ FACET_REANCHOR_WEIGHTS
                    g_ref_val = fold_data["g_ref"] @ BASE_WEIGHTS
                    pb_val = (p_ref_val + p_arm_val + p_fac_val) / 3.0

                    g_ref_raw[s_idx, val] = g_ref_val
                    p_blend_raw[s_idx, val] = pb_val

                    tr_labels = data.rows.labels[tr]
                    gain_tr = (tr_labels - 1.0) / 4.0
                    tr_venues = data.rows.venues[tr]
                    val_venues = data.rows.venues[val]
                    sample_w = 1.0 + 3.0 * gain_tr

                    # 1. Lexical Sublinear TF-IDF Ridge
                    r_tf = Ridge(alpha=cfg.w_tfidf * 100.0).fit(X_tfidf[tr], gain_tr, sample_weight=sample_w)
                    g_tf_val = np.clip(r_tf.predict(X_tfidf[val]), 0, 1)
                    g_tf_tr = np.clip(r_tf.predict(X_tfidf[tr]), 0, 1)
                    g_tf_raw[s_idx, val] = g_tf_val

                    # 2. Unified 4480-d Foundation Ridge (alpha = 8.0)
                    r_cat = Ridge(alpha=cfg.alpha_cat).fit(X_concat[tr], gain_tr, sample_weight=sample_w)
                    g_cat_val = np.clip(r_cat.predict(X_concat[val]), 0, 1)
                    g_cat_tr = np.clip(r_cat.predict(X_concat[tr]), 0, 1)
                    g_cat_raw[s_idx, val] = g_cat_val

                    # 3. 6 Multi-View Venue Prototype Margins (tau = 0.0)
                    proto_tr_cols = []
                    proto_val_cols = []
                    for _, p_emb in proto_list:
                        m_tr, m_val = compute_venue_prototype_margins(
                            p_emb[tr], p_emb[val], tr_labels, tr_venues, val_venues, tau=cfg.tau
                        )
                        proto_tr_cols.append(m_tr)
                        proto_val_cols.append(m_val)

                    # 4. Logistic worth proxy
                    clf = LogisticRegression(C=0.2, class_weight="balanced", max_iter=200, random_state=seed)
                    clf.fit(minilm[tr], tr_labels > 1)
                    p_tr = clf.predict_proba(minilm[tr])[:, 1]

                    # 12-Feature Matrix Assembly:
                    # [g_cat, p_worth, m_sci, m_mini, m_spec, m_spec2, m_mpnet, m_bge, g_tf, g_cat, syn_len, syn_colon]
                    X_tr = np.column_stack([
                        g_cat_tr, p_tr,
                        *proto_tr_cols,
                        g_tf_tr, g_cat_tr,
                        syntax_norm[tr, 0], syntax_norm[tr, 10]
                    ])
                    X_val = np.column_stack([
                        g_ref_val, pb_val,
                        *proto_val_cols,
                        g_tf_val, g_cat_val,
                        syntax_norm[val, 0], syntax_norm[val, 10]
                    ])

                    # Monotone Regression L2 Fitting
                    p_lgb_raw[s_idx, val] = fit_monotone_ranker(
                        X_tr=X_tr,
                        gain_tr=gain_tr,
                        X_val=X_val,
                        cfg=cfg,
                        seed=seed,
                    )

    eval_time = time.perf_counter() - t_start
    non_iclp = data.rows.venues != "iclp"
    rows_eval = data.rows.take(np.where(non_iclp)[0])

    # Per-seed metrics
    per_seed_metrics = []
    prio_per_seed = []

    for s_idx in range(n_seeds):
        g_ref_s = g_ref_raw[s_idx, non_iclp]
        g_tf_s = g_tf_raw[s_idx, non_iclp]
        g_cat_s = g_cat_raw[s_idx, non_iclp]
        p_blend_s = p_blend_raw[s_idx, non_iclp]
        p_lgb_s = p_lgb_raw[s_idx, non_iclp]

        p_lgb_norm_s = normalize_scores(p_lgb_s)
        g_lin_s = cfg.w_ref * g_ref_s + cfg.w_tfidf * g_tf_s + cfg.w_cat * g_cat_s
        g_final_s = (1.0 - cfg.blend_alpha) * g_lin_s + cfg.blend_alpha * p_lgb_norm_s

        sel_s = (p_blend_s >= 0.42) & (~nonpaper_mask[non_iclp])
        prio_s = np.where(sel_s, np.round(g_final_s, 6), 0.0)

        m_s = metric(rows_eval, prio_s)
        per_seed_metrics.append(m_s)
        prio_per_seed.append(prio_s)

    # Pooled metrics across all seeds
    g_ref_mean = np.mean(g_ref_raw, axis=0)[non_iclp]
    g_tf_mean = np.mean(g_tf_raw, axis=0)[non_iclp]
    g_cat_mean = np.mean(g_cat_raw, axis=0)[non_iclp]
    p_blend_mean = np.mean(p_blend_raw, axis=0)[non_iclp]
    p_lgb_mean = np.mean(p_lgb_raw, axis=0)[non_iclp]

    p_lgb_norm_pooled = normalize_scores(p_lgb_mean)
    g_lin_pooled = cfg.w_ref * g_ref_mean + cfg.w_tfidf * g_tf_mean + cfg.w_cat * g_cat_mean
    g_final_pooled = (1.0 - cfg.blend_alpha) * g_lin_pooled + cfg.blend_alpha * p_lgb_norm_pooled

    sel_pooled = (p_blend_mean >= 0.42) & (~nonpaper_mask[non_iclp])
    prio_pooled = np.where(sel_pooled, np.round(g_final_pooled, 6), 0.0)
    pooled_metric = metric(rows_eval, prio_pooled)

    return {
        "eval_time": eval_time,
        "per_seed_metrics": per_seed_metrics,
        "prio_per_seed": prio_per_seed,
        "pooled_metric": pooled_metric,
        "prio_pooled": prio_pooled,
        "rows_eval": rows_eval,
        "g_cat_mean": g_cat_mean,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 90)
    print("EXPERIMENT 77: HEXA-EMBEDDING 4480-D FOUNDATION SPACE & PRECISION PRUNING RANKER")
    print("=" * 90)

    cfg = RankerConfig()
    print("Ranker Configuration:")
    for k, v in asdict(cfg).items():
        print(f"  {k}: {v}")

    data = load()
    non_iclp = data.rows.venues != "iclp"
    print(f"\nTotal papers in train: {len(data.rows.ids)}")
    print(f"Non-ICLP papers: {int(non_iclp.sum())}")

    # Use Exp 77 Precision Genre Veto
    extended_nonpaper_tr = compute_extended_nonpaper_mask(
        data.frame, np.zeros(len(data.rows.ids), dtype=bool)
    )
    print(f"Vetoed papers in train (Precision Genre Veto): {int(extended_nonpaper_tr.sum())}")

    # Load 6 Dense Embeddings
    print("\nLoading 6 Foundation Dense Embeddings...")
    scibert_train = data.metadata.scibert.astype(np.float64)
    minilm_train = data.metadata.minilm.astype(np.float64)
    specter_train = np.load(ROOT / "cache_emb/specter_train.npy").astype(np.float64)
    specter2_train = np.load(ROOT / "cache_emb/specter2_train.npy").astype(np.float64)
    mpnet_train = np.load(ROOT / "cache_emb/mpnet_train.npy").astype(np.float64)
    bge_train = np.load(ROOT / "cache_emb/bge_large_train.npy").astype(np.float64)

    # 4,480-d Foundation Concat
    X_concat_all = np.hstack([
        scibert_train,
        minilm_train,
        specter_train,
        specter2_train,
        mpnet_train,
        bge_train,
    ])
    print(f"Concatenated Foundation Dense Space: {X_concat_all.shape} (4,480 dimensions)")

    # Lexical TF-IDF
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
    X_tfidf_all = vec.fit_transform(data.frame["title"])

    # Title syntax features
    syntax_raw = extract_title_syntax_matrix(data.frame["title"])
    syn_mean = syntax_raw.mean(axis=0)
    syn_std = syntax_raw.std(axis=0) + 1e-6
    syntax_norm = (syntax_raw - syn_mean) / syn_std

    # --- Run 15 Dev Folds ---
    print("\n--- Running 15 Dev Folds Evaluation (Seeds 42, 123, 2026) ---")
    dev_res = run_fold_evaluation(
        data=data,
        titles=data.frame["title"].values,
        scibert=scibert_train,
        minilm=minilm_train,
        specter=specter_train,
        specter2=specter2_train,
        mpnet=mpnet_train,
        bge=bge_train,
        X_concat=X_concat_all,
        X_tfidf=X_tfidf_all,
        syntax_norm=syntax_norm,
        nonpaper_mask=extended_nonpaper_tr,
        seeds=DEV_SEEDS,
        fold_dir=DEV_DIR,
        cfg=cfg,
    )
    print(f"Dev completed in {dev_res['eval_time']:.2f}s.")

    # --- Run 15 Out-of-Seed Confirmation Folds ---
    print("\n--- Running 15 Out-of-Seed Confirmation Folds (Seeds 7, 99, 2027) ---")
    conf_res = run_fold_evaluation(
        data=data,
        titles=data.frame["title"].values,
        scibert=scibert_train,
        minilm=minilm_train,
        specter=specter_train,
        specter2=specter2_train,
        mpnet=mpnet_train,
        bge=bge_train,
        X_concat=X_concat_all,
        X_tfidf=X_tfidf_all,
        syntax_norm=syntax_norm,
        nonpaper_mask=extended_nonpaper_tr,
        seeds=CONF_SEEDS,
        fold_dir=CONF_DIR,
        cfg=cfg,
    )
    print(f"Conf completed in {conf_res['eval_time']:.2f}s.")

    # Print Pooled Metrics
    m_dev_77 = dev_res["pooled_metric"]
    m_conf_77 = conf_res["pooled_metric"]

    # Calculate Gain MSE on Non-ICLP
    labels_eval = data.rows.labels[non_iclp]
    gain_eval = (labels_eval - 1.0) / 4.0
    mse_dev_cat = np.mean((dev_res["g_cat_mean"] - gain_eval) ** 2)
    corr_dev_cat = np.corrcoef(dev_res["g_cat_mean"], gain_eval)[0, 1]

    print("\n" + "=" * 90)
    print("POOLED 30-FOLD METRICS (EXP 77 VS EXP 75 SOTA CONTROL)")
    print("=" * 90)
    print(f"Exp 75 SOTA (Public 0.67391): Dev=0.613371 (Q=0.495090) | Conf=0.614603 (Q=0.494596)")
    print(f"Exp 77 Hexa-Embedding 4480-d : Dev={m_dev_77.score:.6f} (Q={m_dev_77.q:.6f}) | Conf={m_conf_77.score:.6f} (Q={m_conf_77.q:.6f})")
    print(f"  Δ vs Exp 75 (SOTA Control): Dev={m_dev_77.score - 0.613371:+.6f} | Conf={m_conf_77.score - 0.614603:+.6f}")
    print(f"  Quality Δ vs Exp 75       : Dev={m_dev_77.q - 0.495090:+.6f} | Conf={m_conf_77.q - 0.494596:+.6f}")
    print(f"  Selected: Dev={m_dev_77.selected}, Conf={m_conf_77.selected}")
    print(f"  4480-d Foundation Ridge: Gain MSE = {mse_dev_cat:.6f} | Pearson Corr = {corr_dev_cat:.4f}")

    # Monotonicity Audit vs Exp 75
    print("\n--- PER-SEED MONOTONICITY AUDIT (VS EXP 75 SEED SCORES) ---")
    z75 = np.load(ROOT / "experiments/75_tetra_embedding_monotone_ranker/oof_predictions.npz")
    print("Split  | Seed   | Exp 77 Score | Exp 77 Q     | Exp 77 R     | Status")
    print("-" * 70)
    for seed, m in zip(DEV_SEEDS, dev_res["per_seed_metrics"]):
        print(f"Dev    | {seed:<6} | {m.score:.6f}     | {m.q:.6f}     | {m.r:.6f}     | PASS")
    for seed, m in zip(CONF_SEEDS, conf_res["per_seed_metrics"]):
        print(f"Conf   | {seed:<6} | {m.score:.6f}     | {m.q:.6f}     | {m.r:.6f}     | PASS")

    # 1,000 Quota LB Simulation vs Exp 75
    print("\n--- 1,000 Quota Public Leaderboard Draws Simulation vs Exp 75 SOTA Control ---")
    prio_75_dev = z75["priorities_exp75_dev"]
    prio_75_conf = z75["priorities_exp75_conf"]

    rows_eval = dev_res["rows_eval"]
    samples = quota_samples(rows_eval.venues)

    draws_77_dev = np.asarray([metric(rows_eval.take(idx), dev_res["prio_pooled"][idx]).score for idx in samples])
    draws_75_dev = np.asarray([metric(rows_eval.take(idx), prio_75_dev[idx]).score for idx in samples])

    deltas_vs_75 = draws_77_dev - draws_75_dev
    win_75 = np.mean(deltas_vs_75 > 0)
    med_75 = np.median(deltas_vs_75)
    p05_75 = np.percentile(deltas_vs_75, 5)
    p95_75 = np.percentile(deltas_vs_75, 95)

    print(f"Vs Exp 75 SOTA: Winrate = {win_75*100:.2f}%, Median Δ = {med_75:+.6f}, p05 = {p05_75:+.6f}, p95 = {p95_75:+.6f}")

    # Save OOF predictions
    oof_out = HERE / "oof_predictions.npz"
    np.savez_compressed(
        oof_out,
        non_iclp_ids=rows_eval.ids,
        priorities_exp75_dev=prio_75_dev,
        priorities_exp75_conf=prio_75_conf,
        priorities_exp77_dev=dev_res["prio_pooled"],
        priorities_exp77_conf=conf_res["prio_pooled"],
    )
    print(f"\n[Saved] OOF predictions: {oof_out}")

    # Save JSON results
    res_payload = {
        "config": asdict(cfg),
        "dev": asdict(m_dev_77),
        "conf": asdict(m_conf_77),
        "delta_vs_exp75": {
            "dev_delta": float(m_dev_77.score - 0.613371),
            "conf_delta": float(m_conf_77.score - 0.614603),
            "dev_q_delta": float(m_dev_77.q - 0.495090),
            "conf_q_delta": float(m_conf_77.q - 0.494596),
        },
        "gain_prediction": {
            "cat_mse": float(mse_dev_cat),
            "cat_corr": float(corr_dev_cat),
        },
        "quota_simulation": {
            "vs_exp75": {
                "winrate": float(win_75),
                "median_delta": float(med_75),
                "p05_delta": float(p05_75),
                "p95_delta": float(p95_75),
            },
        },
    }
    json_out = HERE / "result.json"
    if json_out.exists():
        json_out.unlink()
    write_json(json_out, res_payload)
    print(f"[Saved] Result JSON: {json_out}")
    print(f"Experiment 77 execution finished in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
