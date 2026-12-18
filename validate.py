"""Recompute Table 1 (tab:ket-qua-oof) directly from saved repo inputs.

Usage:
    python -B validate.py

This script uses no external scoring helpers and does not retrain encoders.
It loads the saved Train metadata, fold splits, first-stage signals, and
baseline OOF predictions already stored in this repository, retrains only the
final-stage LogisticRegression(C=0.15) on each fold, applies the same-venue
swap rule (40 LICS + 34 CAV, keeping top-35 fixed), and verifies all 6 rows
of the OOF table reported in docs/bao-cao/ket-qua.tex.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/18_lever_ab"))
sys.path.insert(0, str(ROOT / "experiments/44_domain_reweighting"))
sys.path.insert(0, str(ROOT / "experiments/77_hexa_embedding_precision_ranker"))
sys.path.insert(0, str(ROOT / "experiments/114_elite_nearest_neighbor_synergy"))

from c44_inputs import load
from c77_veto import compute_genre_veto_mask
from c114_inputs import load_inputs
from scoring import NONPAPER, compute_metric

# Expected values from docs/bao-cao/ket-qua.tex (Table tab:ket-qua-oof).
EXPECTED_OOF = {
    ("A", "Baseline"): (1298, 1009, 0.497371, 0.805911, 0.615119),
    ("A", "Prob"):     (1298, 1030, 0.502328, 0.822684, 0.623778),
    ("A", "Utility"):  (1298, 1030, 0.503658, 0.822684, 0.624803),
    ("B", "Baseline"): (1301, 1016, 0.496784, 0.811502, 0.616289),
    ("B", "Prob"):     (1301, 1035, 0.501715, 0.826677, 0.624448),
    ("B", "Utility"):  (1301, 1035, 0.503206, 0.826677, 0.625602),
}

V_STATS = {
    "cav": (0.2707, 0.2000),
    "kr": (0.4457, 0.2243),
    "lics": (0.2456, 0.1773),
    "lpnmr": (0.5350, 0.2512),
}
W_HEPTA = np.array([0.2471, 0.2836, 0.0296, 0.1236, 0.0559, 0.2043, 0.0559])
DEV_SEEDS = {42, 123, 2026}


def apply_vsig(arr: np.ndarray, venues: np.ndarray) -> np.ndarray:
    out = arr.copy()
    for venue, (mean_v, std_v) in V_STATS.items():
        idx = np.flatnonzero(venues == venue)
        out[idx] = 1.0 / (1.0 + np.exp(-(arr[idx] - mean_v) / std_v))
    return out


def zsub(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return (x[idx] - x[idx].mean()) / (x[idx].std() + 1e-12)


def load_block_signals(mode: str, eval_venues: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tag_l = "dev" if mode == "dev" else "conf"
    tag_s = "d" if mode == "dev" else "c"
    tag_m = "tr"

    s2 = np.load(ROOT / "scratch/cache_v1/signals_v2.npz")
    r8 = np.load(ROOT / "scratch/cache_v1/rich8_preds.npz")
    gq_yn = np.load(ROOT / "scratch/cache_v1/gq_yn.npz")
    p4 = np.load(ROOT / "scratch/cache_v1/p4_signals.npz")
    k130_dir = ROOT / "kaggle/130_specter2_bgelarge_p4_clean/output"
    gq = gq_yn[f"gq_yn_{tag_s}"]

    m_p = np.load(ROOT / f"kaggle/116_ordinal_transformer/output/oof_{tag_l}_pos.npy")
    s117_p = np.load(ROOT / f"kaggle/117_specter2_ordinal_suite/output/specter2_{tag_l}_pos.npy")
    sci_p = np.load(ROOT / f"kaggle/118_scibert_ordinal_suite/output/scibert_{tag_l}_pos.npy")
    mod_p = np.load(ROOT / f"kaggle/119_modernbert_ordinal_suite/output/modernbert_{tag_l}_probs.npy")[:, 0]
    mp_p = np.load(ROOT / f"kaggle/122_mpnet_ordinal_suite/output/mpnet_{tag_l}_probs.npy")[:, 0]
    rob_p = np.load(ROOT / f"kaggle/125_roberta_ordinal_suite/output/roberta_{tag_l}_probs.npy")[:, 0]
    sp130_p = np.load(k130_dir / f"specter2_p4_clean_{tag_l}_probs.npy")[:, 0]
    bg130_p = np.load(k130_dir / f"bge_large_clean_{tag_l}_probs.npy")[:, 0]

    X = np.column_stack([
        m_p, s117_p, sp130_p, bg130_p, sci_p, mod_p, mp_p, rob_p,
        s2[f"bge_{tag_s}"], gq, s2[f"hyb_{tag_s}"], s2[f"rbfp_{tag_s}"],
        s2[f"atf_{tag_s}"], p4[f"au_p4_{tag_s}"],
        s2[f"velo_{tag_m}"], s2[f"refs_vz_{tag_m}"], s2[f"flags_{tag_m}"],
        (eval_venues == "cav").astype(float),
        (eval_venues == "lics").astype(float),
        (eval_venues == "kr").astype(float),
    ])

    m_g = np.load(ROOT / f"kaggle/116_ordinal_transformer/output/oof_{tag_l}_gain.npy")
    s117_g = np.load(ROOT / f"kaggle/117_specter2_ordinal_suite/output/specter2_{tag_l}_gain.npy")
    sci_g = np.load(ROOT / f"kaggle/118_scibert_ordinal_suite/output/scibert_{tag_l}_gain.npy")
    mod_g = np.load(ROOT / f"kaggle/119_modernbert_ordinal_suite/output/modernbert_{tag_l}_gain.npy")
    mp_g = np.load(ROOT / f"kaggle/122_mpnet_ordinal_suite/output/mpnet_{tag_l}_gain.npy")
    rob_g = np.load(ROOT / f"kaggle/125_roberta_ordinal_suite/output/roberta_{tag_l}_gain.npy")
    sp130_g = np.load(k130_dir / f"specter2_p4_clean_{tag_l}_gain.npy")
    bg130_g = np.load(k130_dir / f"bge_large_clean_{tag_l}_gain.npy")

    s_sig = apply_vsig(s117_g, eval_venues)
    hepta_raw = np.column_stack([m_g, s_sig, sci_g, mod_g, mp_g, s2[f"bge_{tag_s}"], rob_g]) @ W_HEPTA
    c128_raw = 0.90 * hepta_raw + 0.10 * s2[f"velo_{tag_m}"]
    octa_gain = 0.68 * c128_raw + 0.16 * bg130_g + 0.04 * sp130_g + 0.06 * gq + 0.06 * s2[f"hyb_{tag_s}"]
    return X, octa_gain, r8[f"n8_{tag_s}"]


def verify_row(block: str, rule: str, labels: np.ndarray, priorities: np.ndarray) -> None:
    m = compute_metric(labels, priorities)
    correct = int((labels[priorities > 0] > 1).sum())
    exp_sel, exp_cor, exp_q, exp_r, exp_s = EXPECTED_OOF[(block, rule)]
    print(f"  {block} | {rule:<8} | sel={m.selected} | correct={correct} | "
          f"Q={m.q:.6f} | R={m.r:.6f} | S={m.score:.6f}")
    assert m.selected == exp_sel, f"{block}/{rule}: selected {m.selected} != {exp_sel}"
    assert correct == exp_cor, f"{block}/{rule}: correct {correct} != {exp_cor}"
    assert abs(m.q - exp_q) < 1e-6, f"{block}/{rule}: Q {m.q:.6f} != {exp_q:.6f}"
    assert abs(m.r - exp_r) < 1e-6, f"{block}/{rule}: R {m.r:.6f} != {exp_r:.6f}"
    assert abs(m.score - exp_s) < 1e-6, f"{block}/{rule}: S {m.score:.6f} != {exp_s:.6f}"


def main() -> int:
    inputs = load_inputs()
    eval_idx = inputs.evaluation
    eval_labels = inputs.labels[eval_idx]
    eval_venues = inputs.train.venues[eval_idx]
    y_pos = (eval_labels > 1).astype(int)

    data = load()
    non_iclp_idx = np.flatnonzero(data.rows.venues != "iclp")
    global_to_eval = {g: e for e, g in enumerate(non_iclp_idx)}

    df_tr = pd.read_csv(ROOT / "downloads/assignment-data-mining-261/train.csv")
    veto_full = compute_genre_veto_mask(df_tr)
    veto_eval = veto_full[eval_idx]
    nonpaper_full = df_tr["title"].fillna("").astype(str).apply(lambda s: bool(NONPAPER.search(s))).values

    print("Filter audit on Train (2,494 rows):")
    print(f"  EDA NONPAPER regex matches : {int(nonpaper_full.sum())} "
          f"(labels={df_tr.loc[nonpaper_full, 'Label'].value_counts().sort_index().to_dict()})")
    print(f"  c77_veto code matches      : {int(veto_full.sum())} "
          f"(labels={df_tr.loc[veto_full, 'Label'].value_counts().sort_index().to_dict()})")
    print(f"  Intersection               : {int((nonpaper_full & veto_full).sum())}\n")

    oof98 = np.load(ROOT / "experiments/98_tensor_neural_synergy_ranker/oof_predictions.npz")

    print("Recomputing Table 1 (tab:ket-qua-oof) on 2,038 eval Train rows:")
    for block, mode, p98_key in [
        ("A", "dev", "priorities_98_dev"),
        ("B", "conf", "priorities_98_conf"),
    ]:
        X, oct_g, n8_g = load_block_signals(mode, eval_venues)
        p_oof = np.zeros(len(eval_labels), dtype=np.float64)
        block_folds = [f for f in inputs.folds if (f.seed in DEV_SEEDS) == (mode == "dev")]
        assert len(block_folds) == 15, f"Expected 15 folds for block {block}, got {len(block_folds)}"
        for f in block_folds:
            tr = np.array([global_to_eval[x] for x in f.training if x in global_to_eval])
            va = np.array([global_to_eval[x] for x in f.validation if x in global_to_eval])
            sc = StandardScaler()
            clf = LogisticRegression(C=0.15, max_iter=1000).fit(sc.fit_transform(X[tr]), y_pos[tr])
            p_oof[va] += clf.predict_proba(sc.transform(X[va]))[:, 1] / 3.0

        p98 = oof98[p98_key]
        verify_row(block, "Baseline", eval_labels, p98)

        ord98 = np.argsort(-p98)
        top35_idx = ord98[:35]
        top35_set = set(top35_idx.tolist())
        top35_min = p98[top35_idx].min()

        sel = (p98 > 0).copy()
        unsel = (~sel) & (~veto_eval)
        new_mask = sel.copy()
        for ven, n_sw in [("lics", 40), ("cav", 34)]:
            cin = sorted(
                [i for i in np.flatnonzero(sel) if (eval_venues[i] == ven) and (i not in top35_set)],
                key=lambda i: p_oof[i],
            )
            cout = sorted(
                [i for i in np.flatnonzero(unsel) if eval_venues[i] == ven],
                key=lambda i: -p_oof[i],
            )
            new_mask[cin[:n_sw]] = False
            new_mask[cout[:n_sw]] = True

        tail_mask = new_mask.copy()
        tail_mask[top35_idx] = False
        tail_idx = np.flatnonzero(tail_mask)

        for rule, score_vec in [
            ("Prob", p_oof[tail_idx]),
            ("Utility", 0.85 * zsub(oct_g, tail_idx) + 0.15 * zsub(n8_g, tail_idx)),
        ]:
            pf = np.zeros(len(eval_labels), dtype=np.float64)
            pf[top35_idx] = p98[top35_idx]
            pf[tail_idx] = 0.01 + (score_vec - score_vec.min()) / (score_vec.max() - score_vec.min() + 1e-12) * (
                top35_min - 0.01 - 1e-5
            )
            verify_row(block, rule, eval_labels, pf)

    print("\nSUCCESS: 6/6 OOF rows matched Table 1 (tab:ket-qua-oof).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
