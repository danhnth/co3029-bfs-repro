"""Pure read-only data & model prediction loader (no side effects)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT, ROOT / "experiments/18_lever_ab", ROOT / "experiments/44_domain_reweighting",
          ROOT / "experiments/77_hexa_embedding_precision_ranker", ROOT / "experiments/114_elite_nearest_neighbor_synergy"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data import load_clean_test
from c44_inputs import load
from c77_veto import compute_genre_veto_mask
from c114_inputs import load_inputs

def load_workspace():
    inputs = load_inputs()
    eval_labels = inputs.labels[inputs.evaluation]
    eval_venues = inputs.train.venues[inputs.evaluation]
    eval_ids = inputs.train.ids[inputs.evaluation].astype(int)
    y_pos = (eval_labels > 1).astype(int)
    y_gain = (eval_labels.astype(np.float64) - 1.0) / 4.0
    total_rel = int(y_pos.sum())

    data = load()
    non_iclp_idx = np.flatnonzero(data.rows.venues != "iclp")
    global_to_eval = {g: e for e, g in enumerate(non_iclp_idx)}
    dev_seeds = {42, 123, 2026}

    clean_test = load_clean_test(ROOT / "downloads/assignment-data-mining-261/Test.csv")
    test_ids = clean_test["id"].values.astype(int)
    test_venues = clean_test["venue"].fillna("").str.lower().values
    veto_test = compute_genre_veto_mask(clean_test)

    train_all = pd.read_csv(ROOT / "downloads/assignment-data-mining-261/train.csv")
    train_eval_df = train_all.set_index("id").loc[eval_ids].reset_index()
    veto_eval = compute_genre_veto_mask(train_eval_df)

    meta_tr = pd.read_csv(ROOT / "cache_metadata/metadata_train.csv").set_index("id").loc[eval_ids].reset_index()
    meta_te = pd.read_csv(ROOT / "cache_metadata/metadata_test.csv").set_index("id").loc[test_ids].reset_index()

    oof98 = np.load(ROOT / "experiments/98_tensor_neural_synergy_ranker/oof_predictions.npz")
    pri98_dev = oof98["priorities_98_dev"]; pri98_conf = oof98["priorities_98_conf"]
    p_t_98 = pd.read_csv(ROOT / "submissions/exp98_tensor_neural_synergy_ranker.csv").set_index("id").loc[test_ids]["priority"].values
    p_t_120 = pd.read_csv(ROOT / "submissions/exp120_quad_transformer_zero_eviction_k375.csv").set_index("id").loc[test_ids]["priority"].values

    s2 = np.load(ROOT / "scratch/cache_v1/signals_v2.npz")
    r8 = np.load(ROOT / "scratch/cache_v1/rich8_preds.npz")
    gq_yn = np.load(ROOT / "scratch/cache_v1/gq_yn.npz")
    p4c = np.load(ROOT / "scratch/cache_v1/p4_signals.npz")
    k130_dir = ROOT / "kaggle/130_specter2_bgelarge_p4_clean/output"
    k131_dir = ROOT / "kaggle/131_specter2_ta_deberta_large_clean/output"
    k132_dir = ROOT / "kaggle/132_bgem3_clean/output"

    v_stats = {'cav': (0.2707, 0.2000), 'kr': (0.4457, 0.2243), 'lics': (0.2456, 0.1773), 'lpnmr': (0.5350, 0.2512)}
    def apply_vsig(arr, venues):
        out = arr.copy()
        for v, (mv, sv) in v_stats.items():
            iv = np.flatnonzero(venues == v)
            out[iv] = 1.0 / (1.0 + np.exp(-(arr[iv] - mv) / sv))
        return out

    w_hepta = np.array([0.2471, 0.2836, 0.0296, 0.1236, 0.0559, 0.2043, 0.0559])
    def _mode(mode):
        if mode == "test":
            venues = test_venues; tag_l, tag_s, tag_m = "test", "t", "te"; has_abs = (meta_te["abstract"].fillna("").str.len().values > 20).astype(float)
        elif mode == "dev":
            venues = eval_venues; tag_l, tag_s, tag_m = "dev", "d", "tr"; has_abs = (meta_tr["abstract"].fillna("").str.len().values > 20).astype(float)
        else:
            venues = eval_venues; tag_l, tag_s, tag_m = "conf", "c", "tr"; has_abs = (meta_tr["abstract"].fillna("").str.len().values > 20).astype(float)

        m_p = np.load(ROOT / f"kaggle/116_ordinal_transformer/output/{'test_pos_mean' if mode=='test' else f'oof_{tag_l}_pos'}.npy")
        s117_p = np.load(ROOT / f"kaggle/117_specter2_ordinal_suite/output/specter2_{tag_l}_pos.npy")
        sci_p = np.load(ROOT / f"kaggle/118_scibert_ordinal_suite/output/scibert_{tag_l}_pos.npy")
        mod_p = np.load(ROOT / f"kaggle/119_modernbert_ordinal_suite/output/modernbert_{tag_l}_probs.npy")[:, 0]
        mp_p = np.load(ROOT / f"kaggle/122_mpnet_ordinal_suite/output/mpnet_{tag_l}_probs.npy")[:, 0]
        rob_p = np.load(ROOT / f"kaggle/125_roberta_ordinal_suite/output/roberta_{tag_l}_probs.npy")[:, 0]
        sp130_pr = np.load(k130_dir / f"specter2_p4_clean_{tag_l}_probs.npy")
        bg130_pr = np.load(k130_dir / f"bge_large_clean_{tag_l}_probs.npy")
        ta_pr = np.load(k131_dir / f"specter2_ta_131_{tag_l}_probs.npy")
        deb_pr = np.load(k131_dir / f"deberta_large_131_{tag_l}_probs.npy")
        bm3_pr = np.load(k132_dir / f"bge_m3_ft_132_{tag_l}_probs.npy")

        m_g = np.load(ROOT / f"kaggle/116_ordinal_transformer/output/{'test_gain_mean' if mode=='test' else f'oof_{tag_l}_gain'}.npy")
        s117_g = apply_vsig(np.load(ROOT / f"kaggle/117_specter2_ordinal_suite/output/specter2_{tag_l}_gain.npy"), venues)
        sci_g = np.load(ROOT / f"kaggle/118_scibert_ordinal_suite/output/scibert_{tag_l}_gain.npy")
        mod_g = np.load(ROOT / f"kaggle/119_modernbert_ordinal_suite/output/modernbert_{tag_l}_gain.npy")
        mp_g = np.load(ROOT / f"kaggle/122_mpnet_ordinal_suite/output/mpnet_{tag_l}_gain.npy")
        rob_g = np.load(ROOT / f"kaggle/125_roberta_ordinal_suite/output/roberta_{tag_l}_gain.npy")
        sp130_g = np.load(k130_dir / f"specter2_p4_clean_{tag_l}_gain.npy")
        bg130_g = np.load(k130_dir / f"bge_large_clean_{tag_l}_gain.npy")
        ta_g = np.load(k131_dir / f"specter2_ta_131_{tag_l}_gain.npy")
        deb_g = np.load(k131_dir / f"deberta_large_131_{tag_l}_gain.npy")
        bm3_g = np.load(k132_dir / f"bge_m3_ft_132_{tag_l}_gain.npy")

        ta_cal = ta_g.copy()
        for a in [0.0, 1.0]:
            ma = has_abs == a
            ta_cal[ma] = ta_g[ma] - (ta_g[ma].mean() - sp130_g[ma].mean())

        gq = gq_yn[f"gq_yn_{tag_s}"]
        hepta = np.column_stack([m_g, s117_g, sci_g, mod_g, mp_g, s2[f"bge_{tag_s}"], rob_g]) @ w_hepta
        c128 = 0.90 * hepta + 0.10 * s2[f"velo_{tag_m}"]
        octa = 0.68 * c128 + 0.16 * bg130_g + 0.04 * sp130_g + 0.06 * gq + 0.06 * s2[f"hyb_{tag_s}"]

        X_old = np.column_stack([
            m_p, s117_p, sp130_pr[:,0], bg130_pr[:,0], sci_p, mod_p, mp_p, rob_p,
            s2[f"bge_{tag_s}"], gq, s2[f"hyb_{tag_s}"], s2[f"rbfp_{tag_s}"],
            s2[f"atf_{tag_s}"], p4c[f"au_p4_{tag_s}"],
            s2[f"velo_{tag_m}"], s2[f"refs_vz_{tag_m}"], s2[f"flags_{tag_m}"],
            (venues == "cav").astype(float), (venues == "lics").astype(float), (venues == "kr").astype(float),
        ])
        X_new = np.column_stack([X_old, ta_pr[:,0], deb_pr[:,0], bm3_pr[:,0], ta_g, deb_g, bm3_g])
        return dict(
            octa=octa, n8=r8[f"n8_{tag_s}"], bm3_g=bm3_g, ta_cal=ta_cal, ta_g=ta_g, sp130_g=sp130_g, bg130_g=bg130_g,
            hyb=s2[f"hyb_{tag_s}"], gq=gq, bge_r=s2[f"bge_{tag_s}"], atf=s2[f"atf_{tag_s}"],
            velo=s2[f"velo_{tag_m}"], refs=s2[f"refs_vz_{tag_m}"], flags=s2[f"flags_{tag_m}"],
            m_g=m_g, s117_g=s117_g, sci_g=sci_g, mod_g=mod_g, mp_g=mp_g, rob_g=rob_g,
            sp130_pr=sp130_pr, bg130_pr=bg130_pr, ta_pr=ta_pr, bm3_pr=bm3_pr,
            has_abs=has_abs, X_old=X_old, X_new=X_new,
        )

    return dict(
        inputs=inputs, eval_labels=eval_labels, eval_venues=eval_venues, eval_ids=eval_ids,
        y_pos=y_pos, y_gain=y_gain, total_rel=total_rel, global_to_eval=global_to_eval, dev_seeds=dev_seeds,
        clean_test=clean_test, test_ids=test_ids, test_venues=test_venues, veto_test=veto_test,
        train_all=train_all, train_eval_df=train_eval_df, veto_eval=veto_eval,
        meta_tr=meta_tr, meta_te=meta_te,
        pri98_dev=pri98_dev, pri98_conf=pri98_conf, p_t_98=p_t_98, p_t_120=p_t_120,
        d=_mode("dev"), c=_mode("conf"), t=_mode("test"),
    )

def calc_metric(labels, priorities, total_relevant):
    sel_idx = np.flatnonzero(priorities > 0)
    order = sel_idx[np.argsort(-priorities[sel_idx], kind="stable")]
    weights = 1.0 / np.log2(np.arange(len(order), dtype=np.float64) + 2.0)
    ordered_labels = labels[order]
    gains = (ordered_labels.astype(np.float64) - 1.0) / 4.0
    q = float(np.sum(weights * gains) / np.sum(weights))
    r = float(np.count_nonzero(ordered_labels > 1) / total_relevant)
    return (2.0 * q * r / (q + r) if (q + r) > 0 else 0.0), q, r

def zsub(x, idx):
    out = np.zeros_like(x, dtype=np.float64)
    out[idx] = (x[idx] - x[idx].mean()) / (x[idx].std() + 1e-12)
    return out
