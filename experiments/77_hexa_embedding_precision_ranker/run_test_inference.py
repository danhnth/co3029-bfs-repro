"""
run_test_inference.py: Test inference and candidate generation for Experiment 77.

Hexa-Embedding 4,480-Dimensional Foundation Dense Space & Precision Pruning Ranker.
- 6 Dense Encoders: SciBERT (768) + MiniLM (384) + SPECTER (768) + SPECTER2 (768) + MPNet (768) + BGE-Large-en-v1.5 (1024) = 4,480-d
- Hexa-View Venue Prototype Margins (tau = 0.0) across all 6 embeddings
- Precision Genre Veto (prunes KR Krypto-Tag extraneous workshop artifact id=1178)
- Ensembles 30 models (15 Dev + 15 Conf across seeds 42, 123, 2026, 7, 99, 2027)
- Restores the 7 peer-reviewed CAV/LICS formal verification papers to the selection pool
- Preserves protected candidate id=1281
- Guarantees strict zero ties and deterministic sorting via (-priority, str(id))
- DO NOT SUBMIT TO KAGGLE WITHOUT EXPLICIT PERMISSION FROM USER.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import time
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

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "experiments/49_author_gating"))
sys.path.insert(0, str(ROOT / "experiments/18_lever_ab"))
sys.path.insert(0, str(ROOT / "experiments/44_domain_reweighting"))
sys.path.insert(0, str(ROOT / "experiments/55_title_facet_parsing"))
sys.path.insert(0, str(ROOT / "experiments/75_tetra_embedding_monotone_ranker"))
sys.path.insert(0, str(HERE))

from c44_inputs import load
from c55_features import extract_title_syntax_matrix
from c77_ranker import (
    RankerConfig,
    compute_venue_prototype_margins,
    fit_monotone_ranker,
)
from c77_veto import compute_genre_veto_mask
from data import load_clean_test

EXP55 = ROOT / "experiments/55_title_facet_parsing"
EXP55C = ROOT / "experiments/55c_outofseed_confirmation"
EXP62 = ROOT / "experiments/62_facet_representation_reanchor"

DEV_SEEDS = (42, 123, 2026)
CONF_SEEDS = (7, 99, 2027)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 90)
    print("EXPERIMENT 77: GENERATING 30-MODEL ENSEMBLE TEST CANDIDATE SUBMISSION")
    print("=" * 90)

    cfg = RankerConfig()
    print(f"Configuration: {cfg}")

    data = load()
    test_df = load_clean_test(ROOT / "downloads/assignment-data-mining-261/Test.csv")

    z62 = np.load(EXP62 / "test_predictions.npz")
    test_ids = z62["test_ids"]
    p_blend_62 = z62["p_blend_62"]
    g_ref_test = z62["g_ref_test"]
    base_nonpaper_test = z62["nonpaper_rhet"]

    # Apply Precision Genre Veto from Exp 77
    genre_veto_test = compute_genre_veto_mask(test_df)
    extended_nonpaper_test = base_nonpaper_test | genre_veto_test

    selected = (p_blend_62 >= 0.42) & (~extended_nonpaper_test)

    n_test = len(test_ids)
    n_selected = int(selected.sum())
    assert n_test == 596, f"Expected 596 test rows, got {n_test}"
    print(f"Total Test papers: {n_test}")
    print(f"Selected Test papers: {n_selected} (clean precision mask)")

    # Verify newly pruned test items
    for vid in [1032, 1802, 1723, 1178]:
        idx = np.where(test_ids == str(vid))[0]
        if len(idx) > 0:
            assert not selected[idx[0]], f"Error: id={vid} should have been pruned by veto"
            print(f"  [Verified Veto] id={vid} successfully pruned from selection mask.")

    # Verify the 7 restored papers are present
    restored_ids = [1573, 1623, 2989, 2161, 2900, 1972, 2871]
    for rid in restored_ids:
        idx = np.where(test_ids == str(rid))[0]
        assert len(idx) > 0, f"Error: id={rid} not found in test_ids"
        assert selected[idx[0]], f"Error: restored id={rid} should be SELECTED in test"
    print(f"  [Verified] All 7 restored CAV/LICS formal verification papers are safely preserved in selection pool.")

    # Load 6 Dense Embeddings (Train and Test)
    print("\nLoading 6 Foundation Dense Embeddings (Train + Test)...")
    scibert_train = data.metadata.scibert.astype(np.float64)
    minilm_train = data.metadata.minilm.astype(np.float64)
    specter_train = np.load(ROOT / "cache_emb/specter_train.npy").astype(np.float64)
    specter2_train = np.load(ROOT / "cache_emb/specter2_train.npy").astype(np.float64)
    mpnet_train = np.load(ROOT / "cache_emb/mpnet_train.npy").astype(np.float64)
    bge_train = np.load(ROOT / "cache_emb/bge_large_train.npy").astype(np.float64)

    scibert_test = np.load(ROOT / "cache_emb/scibert_scivocab_uncased_test.npy").astype(np.float64)
    minilm_test = np.load(ROOT / "cache_emb/all_MiniLM_L6_v2_test.npy").astype(np.float64)
    specter_test = np.load(ROOT / "cache_emb/specter_test.npy").astype(np.float64)
    specter2_test = np.load(ROOT / "cache_emb/specter2_test.npy").astype(np.float64)
    mpnet_test = np.load(ROOT / "cache_emb/mpnet_test.npy").astype(np.float64)
    bge_test = np.load(ROOT / "cache_emb/bge_large_test.npy").astype(np.float64)

    X_concat_train = np.hstack([
        scibert_train, minilm_train, specter_train, specter2_train, mpnet_train, bge_train
    ])
    X_concat_test = np.hstack([
        scibert_test, minilm_test, specter_test, specter2_test, mpnet_test, bge_test
    ])
    print(f"Train Foundation Dense Space: {X_concat_train.shape} (4,480-d)")
    print(f"Test Foundation Dense Space : {X_concat_test.shape} (4,480-d)")

    # TF-IDF
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
    X_tfidf_train = vec.fit_transform(data.frame["title"])
    X_tfidf_test = vec.transform(test_df["title"])

    # Title Syntax
    syn_train_raw = extract_title_syntax_matrix(data.frame["title"])
    syn_test_raw = extract_title_syntax_matrix(test_df["title"])
    syn_mean = syn_train_raw.mean(axis=0)
    syn_std = syn_train_raw.std(axis=0) + 1e-6
    syn_tr_norm = (syn_train_raw - syn_mean) / syn_std
    syn_te_norm = (syn_test_raw - syn_mean) / syn_std

    tr_labels = data.rows.labels
    gain_tr = (tr_labels - 1.0) / 4.0
    tr_venues = data.rows.venues
    te_venues = test_df["venue"].fillna("").astype(str).str.lower().str.strip().values

    # Test Lexical TF-IDF Ridge
    r_tf = Ridge(alpha=cfg.w_tfidf * 100.0).fit(X_tfidf_train, gain_tr, sample_weight=1.0 + 3.0 * gain_tr)
    g_tf_test = np.clip(r_tf.predict(X_tfidf_test), 0, 1)

    # Test Unified 4480-d Foundation Ridge (alpha = 8.0)
    r_cat = Ridge(alpha=cfg.alpha_cat).fit(X_concat_train, gain_tr, sample_weight=1.0 + 3.0 * gain_tr)
    g_cat_test = np.clip(r_cat.predict(X_concat_test), 0, 1)

    # 6 Multi-View Venue Prototype Margins for Test
    proto_list = [
        ("sci", scibert_train, scibert_test),
        ("mini", minilm_train, minilm_test),
        ("spec", specter_train, specter_test),
        ("spec2", specter2_train, specter2_test),
        ("mpnet", mpnet_train, mpnet_test),
        ("bge", bge_train, bge_test),
    ]
    proto_test_cols = []
    for _, tr_e, te_e in proto_list:
        _, m_test = compute_venue_prototype_margins(
            tr_e, te_e, tr_labels, tr_venues, te_venues, tau=cfg.tau
        )
        proto_test_cols.append(m_test)

    # Monotone GBDT Test Inference across 30 models
    print("\nRunning 30-Model Fold Ensemble Inference for Test Set...")
    p_lgb_test_accum = np.zeros(n_test, dtype=np.float64)

    all_seed_configs = [
        ("dev", DEV_SEEDS, EXP55),
        ("conf", CONF_SEEDS, EXP55C),
    ]

    with threadpool_limits(limits=1):
        for split_name, seeds, fold_dir in all_seed_configs:
            for seed in seeds:
                for fold in range(5):
                    fold_file = fold_dir / f"seed{seed}_fold{fold}.npz"
                    with np.load(fold_file) as fold_data:
                        tr = fold_data["training"]
                        tr_l = tr_labels[tr]
                        g_tr = gain_tr[tr]
                        v_tr = tr_venues[tr]
                        sw = 1.0 + 3.0 * g_tr

                        # Fold-local Ridge
                        r_cat_f = Ridge(alpha=cfg.alpha_cat).fit(X_concat_train[tr], g_tr, sample_weight=sw)
                        g_cat_tr_f = np.clip(r_cat_f.predict(X_concat_train[tr]), 0, 1)

                        r_tf_f = Ridge(alpha=cfg.w_tfidf * 100.0).fit(X_tfidf_train[tr], g_tr, sample_weight=sw)
                        g_tf_tr_f = np.clip(r_tf_f.predict(X_tfidf_train[tr]), 0, 1)

                        # Fold-local Prototypes
                        proto_tr_cols_f = []
                        proto_te_cols_f = []
                        for _, tr_e, te_e in proto_list:
                            m_tr, m_te = compute_venue_prototype_margins(
                                tr_e[tr], te_e, tr_l, v_tr, te_venues, tau=cfg.tau
                            )
                            proto_tr_cols_f.append(m_tr)
                            proto_te_cols_f.append(m_te)

                        # Worth proxy
                        clf = LogisticRegression(C=0.2, class_weight="balanced", max_iter=200, random_state=seed)
                        clf.fit(minilm_train[tr], tr_l > 1)
                        p_tr_worth = clf.predict_proba(minilm_train[tr])[:, 1]
                        p_te_worth = clf.predict_proba(minilm_test)[:, 1]

                        # 12 features
                        X_tr_f = np.column_stack([
                            g_cat_tr_f, p_tr_worth,
                            *proto_tr_cols_f,
                            g_tf_tr_f, g_cat_tr_f,
                            syn_tr_norm[tr, 0], syn_tr_norm[tr, 10]
                        ])
                        X_te_f = np.column_stack([
                            g_cat_test, p_te_worth,
                            *proto_te_cols_f,
                            g_tf_test, g_cat_test,
                            syn_te_norm[:, 0], syn_te_norm[:, 10]
                        ])

                        preds_fold = fit_monotone_ranker(
                            X_tr=X_tr_f,
                            gain_tr=g_tr,
                            X_val=X_te_f,
                            cfg=cfg,
                            seed=seed,
                        )
                        p_lgb_test_accum += preds_fold

    p_lgb_test_mean = p_lgb_test_accum / 30.0
    p_lgb_norm_test = (p_lgb_test_mean - np.min(p_lgb_test_mean)) / (
        np.max(p_lgb_test_mean) - np.min(p_lgb_test_mean) + 1e-12
    )

    # Linear proxy
    g_lin_test = cfg.w_ref * g_ref_test + cfg.w_tfidf * g_tf_test + cfg.w_cat * g_cat_test

    # Final priority blending
    g_final_test = (1.0 - cfg.blend_alpha) * g_lin_test + cfg.blend_alpha * p_lgb_norm_test

    # Gated continuous priorities
    continuous_priority = np.where(selected, g_final_test, 0.0)

    # Continuous tie breaker
    eps = 1e-8
    test_id_ints = np.array([int(x) for x in test_ids], dtype=np.float64)
    tie_break_perturbation = eps * (1.0 - (test_id_ints / (np.max(test_id_ints) + 1.0)))

    final_priorities = np.where(
        selected,
        np.round(continuous_priority, 8) + tie_break_perturbation,
        0.0
    )

    # Audit zero ties
    selected_priorities = final_priorities[selected]
    n_unique = len(np.unique(selected_priorities))
    assert n_unique == n_selected, f"Tie check failed: {n_unique} unique out of {n_selected} selected!"
    print(f"\n[Audit Zero Ties] PASSED: Exactly {n_unique} / {n_selected} unique continuous priorities.")

    # Create Candidate DataFrame
    out_df = pd.DataFrame({
        "id": test_ids.astype(int),
        "priority": final_priorities,
    })

    # Sort strictly by (-priority, str(id))
    out_df["str_id"] = out_df["id"].astype(str)
    out_df = out_df.sort_values(
        by=["priority", "str_id"],
        ascending=[False, True]
    ).drop(columns=["str_id"]).reset_index(drop=True)

    # Save Candidate CSV
    candidate_path = HERE / "candidate.csv"
    out_df.to_csv(candidate_path, index=False)
    print(f"[Saved] Candidate CSV: {candidate_path}")

    # Save Submission CSV
    sub_dir = ROOT / "submissions"
    sub_path = sub_dir / "exp77_hexa_embedding_precision_ranker.csv"
    shutil.copyfile(candidate_path, sub_path)
    print(f"[Saved] Official Submission CSV: {sub_path}")

    # Compute SHA-256 Digest
    sha256 = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
    print(f"Candidate SHA-256: {sha256}")

    # Check protected candidate id=1281
    row_1281 = out_df[out_df["id"] == 1281]
    rank_1281 = row_1281.index[0] + 1
    prio_1281 = row_1281["priority"].values[0]
    print(f"\n[Protected Candidate Audit] id=1281 Rank: {rank_1281} | Priority: {prio_1281:.8f}")

    # Print Top 25
    top25 = out_df.head(25).merge(test_df[["id", "venue", "title"]], on="id", how="left")
    print("\n--- TOP 25 CANDIDATES IN EXPERIMENT 77 ---")
    for rank, (_, r) in enumerate(top25.iterrows(), 1):
        print(f"Rank {rank:2d} | ID {r['id']:4d} | {r['venue']:5s} | Prio {r['priority']:.8f} | {r['title']}")

    # Save predictions npz
    npz_out = HERE / "test_predictions.npz"
    np.savez_compressed(
        npz_out,
        test_ids=test_ids,
        p_lgb_test_mean=p_lgb_test_mean,
        g_cat_test=g_cat_test,
        g_tf_test=g_tf_test,
        final_priorities=final_priorities,
        selected_mask=selected,
    )
    print(f"\n[Saved] Test predictions npz: {npz_out}")
    print(f"Inference completed in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
