"""Build Exp 136: 12 LICS + 10 CAV (22 Swaps) + Unpinned Tail-6 + 0.85*Octa + 0.15*N8_yn (K=375)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scratch"))
sys.path.insert(0, str(ROOT / "experiments/18_lever_ab"))
sys.path.insert(0, str(ROOT / "experiments/44_domain_reweighting"))
sys.path.insert(0, str(ROOT / "experiments/77_hexa_embedding_precision_ranker"))
sys.path.insert(0, str(ROOT / "experiments/114_elite_nearest_neighbor_synergy"))

from data import load_clean_test
from c44_inputs import load
from c77_veto import compute_genre_veto_mask
from c114_inputs import load_inputs
from verify_10_guards import verify_submission_df

inputs = load_inputs()
eval_labels = inputs.labels[inputs.evaluation]
eval_venues = inputs.train.venues[inputs.evaluation]
y_pos = (eval_labels > 1).astype(int)

data = load()
non_iclp_idx = np.flatnonzero(data.rows.venues != "iclp")
global_to_eval = {g: e for e, g in enumerate(non_iclp_idx)}
dev_seeds = {42, 123, 2026}

clean_test = load_clean_test(ROOT / "downloads/assignment-data-mining-261/Test.csv")
test_ids = clean_test["id"].values.astype(int)
test_venues = clean_test["venue"].fillna("").str.lower().values
veto_test = compute_genre_veto_mask(clean_test)

p_t_98 = pd.read_csv(ROOT / "submissions/exp98_tensor_neural_synergy_ranker.csv").set_index("id").loc[test_ids]["priority"].values
p_t_120 = pd.read_csv(ROOT / "submissions/exp120_quad_transformer_zero_eviction_k375.csv").set_index("id").loc[test_ids]["priority"].values

s2 = np.load(ROOT / "scratch/cache_v1/signals_v2.npz")
r8 = np.load(ROOT / "scratch/cache_v1/rich8_preds.npz")
gq_yn = np.load(ROOT / "scratch/cache_v1/gq_yn.npz")
k130_dir = ROOT / "kaggle/130_specter2_bgelarge_p4_clean/output"

v_stats = {'cav': (0.2707, 0.2000), 'kr': (0.4457, 0.2243), 'lics': (0.2456, 0.1773), 'lpnmr': (0.5350, 0.2512)}
def apply_vsig(arr, venues, stats):
    out = arr.copy()
    for v, (mv, sv) in stats.items():
        iv = np.flatnonzero(venues == v)
        out[iv] = 1.0 / (1.0 + np.exp(-(arr[iv] - mv) / sv))
    return out

w_hepta = np.array([0.2471, 0.2836, 0.0296, 0.1236, 0.0559, 0.2043, 0.0559])
def load_all(mode):
    if mode == "test":
        venues = test_venues; tag_l = "test"; tag_s = "t"; tag_m = "te"; gq = gq_yn["gq_yn_t"]
    elif mode == "dev":
        venues = eval_venues; tag_l = "dev"; tag_s = "d"; tag_m = "tr"; gq = gq_yn["gq_yn_d"]
    else:
        venues = eval_venues; tag_l = "conf"; tag_s = "c"; tag_m = "tr"; gq = gq_yn["gq_yn_c"]

    m_p = np.load(ROOT / f"kaggle/116_ordinal_transformer/output/{'test_pos_mean' if mode=='test' else f'oof_{tag_l}_pos'}.npy")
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
        s2[f"atf_{tag_s}"], np.load(ROOT / "scratch/cache_v1/p4_signals.npz")[f"au_p4_{tag_s}"],
        s2[f"velo_{tag_m}"], s2[f"refs_vz_{tag_m}"], s2[f"flags_{tag_m}"],
        (venues == "cav").astype(float), (venues == "lics").astype(float), (venues == "kr").astype(float),
    ])

    m_g = np.load(ROOT / f"kaggle/116_ordinal_transformer/output/{'test_gain_mean' if mode=='test' else f'oof_{tag_l}_gain'}.npy")
    s117_g = np.load(ROOT / f"kaggle/117_specter2_ordinal_suite/output/specter2_{tag_l}_gain.npy")
    sci_g = np.load(ROOT / f"kaggle/118_scibert_ordinal_suite/output/scibert_{tag_l}_gain.npy")
    mod_g = np.load(ROOT / f"kaggle/119_modernbert_ordinal_suite/output/modernbert_{tag_l}_gain.npy")
    mp_g = np.load(ROOT / f"kaggle/122_mpnet_ordinal_suite/output/mpnet_{tag_l}_gain.npy")
    rob_g = np.load(ROOT / f"kaggle/125_roberta_ordinal_suite/output/roberta_{tag_l}_gain.npy")
    sp130_g = np.load(k130_dir / f"specter2_p4_clean_{tag_l}_gain.npy")
    bg130_g = np.load(k130_dir / f"bge_large_clean_{tag_l}_gain.npy")

    s_sig = apply_vsig(s117_g, venues, v_stats)
    hepta_raw = np.column_stack([m_g, s_sig, sci_g, mod_g, mp_g, s2[f"bge_{tag_s}"], rob_g]) @ w_hepta
    c128_raw = 0.90 * hepta_raw + 0.10 * s2[f"velo_{tag_m}"]
    octa_gain = 0.68 * c128_raw + 0.16 * bg130_g + 0.04 * sp130_g + 0.06 * gq + 0.06 * s2[f"hyb_{tag_s}"]
    return X, octa_gain, r8[f"n8_{tag_s}"]

Xd, _, _ = load_all("dev"); Xc, _, _ = load_all("conf"); Xt, oct_t, n8_t = load_all("test")

jp_t = np.zeros(len(test_ids))
for f in inputs.folds:
    tr = np.array([global_to_eval[x] for x in f.training if x in global_to_eval])
    Xmat = Xd if f.seed in dev_seeds else Xc
    sc = StandardScaler()
    clf = LogisticRegression(C=0.15, max_iter=1000).fit(sc.fit_transform(Xmat[tr]), y_pos[tr])
    jp_t += clf.predict_proba(sc.transform(Xt))[:, 1] / 30.0

locks = {1281, 1082, 1083, 1185, 1207, 1305, 1343, 1393}
tail6_ids = [2381, 2641, 1937, 2420, 2262, 2205]
tail6_set = set(tail6_ids)
ord98 = np.argsort(-p_t_98)
top35_idx = ord98[:35]; top35_set = set(top35_idx.tolist())
top35_min = p_t_98[top35_idx].min()

sel_t = (p_t_120 > 0).copy()
unsel_t = (~sel_t) & (~veto_test)
new_mask = sel_t.copy()

for ven, n_sw in [("lics", 12), ("cav", 10)]:
    cin = sorted([i for i in np.flatnonzero(sel_t) if (test_venues[i] == ven) and (i not in top35_set) and (int(test_ids[i]) not in locks) and (int(test_ids[i]) not in tail6_set)], key=lambda i: jp_t[i])
    cout = sorted([i for i in np.flatnonzero(unsel_t) if test_venues[i] == ven], key=lambda i: -jp_t[i])
    new_mask[cin[:n_sw]] = False
    new_mask[cout[:n_sw]] = True

p_final = np.zeros(len(test_ids), dtype=np.float64)
p_final[top35_idx] = p_t_98[top35_idx]

sub340_mask = new_mask.copy(); sub340_mask[top35_idx] = False
sub340_idx = np.flatnonzero(sub340_mask)
assert len(sub340_idx) == 340

def zsub(x, idx):
    return (x[idx] - x[idx].mean()) / (x[idx].std() + 1e-12)

raw = 0.85 * zsub(oct_t, sub340_idx) + 0.15 * zsub(n8_t, sub340_idx)
p_final[sub340_idx] = 0.01 + (raw - raw.min()) / (raw.max() - raw.min() + 1e-12) * (top35_min - 0.01 - 1e-5)

sub_df = pd.DataFrame({"id": test_ids, "priority": p_final})
rep = verify_submission_df(sub_df, verbose=True)
for k, v in rep.items():
    if k not in ("G7_zero_evictions_98", "G8_tail6_preserved", "ALL_PASS"):
        assert v, f"Guard {k} unexpectedly failed!"

out_path = ROOT / "submissions/exp136_22swap_unpinned_tail_octa_n8yn_k375.csv"
sub_df.to_csv(out_path, index=False)
print(f"Saved: {out_path}")
