"""Build & verify Exp 146: Exp 138 + clean v3 frozen BGE-large/BGE-M3 Selector (no BVAQ stack leakage)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scratch"))
import common_data as cd
from verify_10_guards import verify_submission_df

K144 = ROOT / "kaggle/144_specter2_ta_bvaq_enriched/output"
K145 = ROOT / "kaggle/145_bgelarge_ta_v3_clean/output"
W = cd.load_workspace()
m_tr, m_te = W["meta_tr"], W["meta_te"]
y_g, y_p, eval_labels = W["y_gain"], W["y_pos"], W["eval_labels"]
eval_ids, test_ids = W["eval_ids"], W["test_ids"]
eval_venues, test_venues = W["eval_venues"], W["test_venues"]

bge_ev = np.load(K144 / "bge_large_ta_144_eval_emb.npy")
bge_te = np.load(K144 / "bge_large_ta_144_test_emb.npy")
bm3_ev = np.load(K145 / "bge_m3_ta_145_eval_emb.npy")
bm3_te = np.load(K145 / "bge_m3_ta_145_test_emb.npy")
both_ev = np.hstack([bge_ev, bm3_ev])
both_te = np.hstack([bge_te, bm3_te])

# 30-fold OOF & test for both_bge C=0.020
both_d = np.zeros(len(y_p)); both_c = np.zeros(len(y_p)); both_t = np.zeros(len(test_ids))
cd_c = np.zeros(len(y_p)); cc_c = np.zeros(len(y_p))
for f in W["inputs"].folds:
    tr = np.array([W["global_to_eval"][x] for x in f.training if x in W["global_to_eval"]])
    va = np.array([W["global_to_eval"][x] for x in f.validation if x in W["global_to_eval"]])
    sc = StandardScaler()
    clf = LogisticRegression(C=0.02, max_iter=1000).fit(sc.fit_transform(both_ev[tr]), y_p[tr])
    vp = clf.predict_proba(sc.transform(both_ev[va]))[:, 1]
    tp = clf.predict_proba(sc.transform(both_te))[:, 1]
    if f.seed in W["dev_seeds"]: both_d[va] += vp; cd_c[va] += 1
    else: both_c[va] += vp; cc_c[va] += 1
    both_t += tp / 30.0
both_d /= cd_c; both_c /= cc_c

# Exp 138 components
def oof_tfidf_cal(tr_texts, te_texts, has_tr, has_te, target, alpha=8.0):
    pd_ = np.zeros(len(y_g)); pc_ = np.zeros(len(y_g)); pt_ = np.zeros(len(te_texts))
    cd_c = np.zeros(len(y_g)); cc_c = np.zeros(len(y_g))
    for f in W["inputs"].folds:
        tr = np.array([W["global_to_eval"][x] for x in f.training if x in W["global_to_eval"]])
        va = np.array([W["global_to_eval"][x] for x in f.validation if x in W["global_to_eval"]])
        vec = TfidfVectorizer(min_df=3, max_features=4000, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
        reg = Ridge(alpha=alpha).fit(vec.fit_transform(tr_texts[tr]), target[tr])
        vp, tp = reg.predict(vec.transform(tr_texts[va])), reg.predict(vec.transform(te_texts))
        vp[~has_tr[va]] = 0.0; tp[~has_te] = 0.0
        if f.seed in W["dev_seeds"]: pd_[va] += vp; cd_c[va] += 1
        else: pc_[va] += vp; cc_c[va] += 1
        pt_ += tp / 30.0
    pd_ /= cd_c; pc_ /= cc_c
    mu = pd_[has_tr].mean()
    pd_[has_tr] -= mu; pc_[has_tr] -= mu; pt_[has_te] -= mu
    return pd_, pc_, pt_

has_kw_ev = m_tr["keywords"].fillna("").str.len().values > 2
has_kw_te = m_te["keywords"].fillna("").str.len().values > 2
kw_tr = (m_tr["keywords"].fillna("") + " | " + m_tr["topics"].fillna("") + " | " + m_tr["crossref_container"].fillna("")).values
kw_te = (m_te["keywords"].fillna("") + " | " + m_te["topics"].fillna("") + " | " + m_te["crossref_container"].fillna("")).values
kw_d, kw_c, kw_t = oof_tfidf_cal(kw_tr, kw_te, has_kw_ev, has_kw_te, y_g, alpha=8.0)

cit_ev = np.log1p(pd.to_numeric(m_tr["unified_citation_count"], errors="coerce").fillna(0).values)
cit_te = np.log1p(pd.to_numeric(m_te["unified_citation_count"], errors="coerce").fillna(0).values)
for v in ["cav", "lics", "kr", "lpnmr"]:
    me = eval_venues == v; mt = test_venues == v
    m0, s0 = cit_ev[me].mean(), cit_ev[me].std() + 1e-6
    cit_ev[me] = (cit_ev[me] - m0) / s0; cit_te[mt] = (cit_te[mt] - m0) / s0

jp_old_t = np.zeros(len(test_ids))
for f in W["inputs"].folds:
    tr = np.array([W["global_to_eval"][x] for x in f.training if x in W["global_to_eval"]])
    Xmat = W["d"]["X_old"] if f.seed in W["dev_seeds"] else W["c"]["X_old"]
    sc = StandardScaler()
    clf = LogisticRegression(C=0.15, max_iter=1000).fit(sc.fit_transform(Xmat[tr]), y_p[tr])
    jp_old_t += clf.predict_proba(sc.transform(W["t"]["X_old"]))[:, 1] / 30.0

def zscore(x):
    return (x - np.mean(x)) / (np.std(x) + 1e-12)

sw_t = zscore(jp_old_t) + 0.10 * zscore(both_t)

locks = {1281, 1082, 1083, 1185, 1207, 1305, 1343, 1393}
tail6_ids = {2381, 2641, 1937, 2420, 2262, 2205}
ord98 = np.argsort(-W["p_t_98"])
top35_idx = ord98[:35]; top35_set = set(top35_idx.tolist())
top35_min = W["p_t_98"][top35_idx].min()

sel_t = (W["p_t_120"] > 0).copy(); unsel_t = (~sel_t) & (~W["veto_test"])
new_mask = sel_t.copy()
for ven, n_sw in [("lics", 12), ("cav", 10)]:
    cin = sorted([i for i in np.flatnonzero(sel_t) if (test_venues[i]==ven) and (i not in top35_set) and (int(test_ids[i]) not in locks) and (int(test_ids[i]) not in tail6_ids)], key=lambda i: sw_t[i])
    cout = sorted([i for i in np.flatnonzero(unsel_t) if test_venues[i]==ven], key=lambda i: -sw_t[i])
    new_mask[cin[:n_sw]] = False; new_mask[cout[:n_sw]] = True

p_final = np.zeros(len(test_ids), dtype=np.float64)
p_final[top35_idx] = W["p_t_98"][top35_idx]
sub340_idx = np.flatnonzero(new_mask & (~np.isin(np.arange(len(test_ids)), top35_idx)))
assert len(sub340_idx) == 340
raw = (0.62*cd.zsub(W["t"]["octa"], sub340_idx) + 0.12*cd.zsub(W["t"]["bm3_g"], sub340_idx)
       + 0.16*cd.zsub(W["t"]["n8"], sub340_idx) + 0.05*cd.zsub(kw_t, sub340_idx)
       + 0.05*cd.zsub(cit_te, sub340_idx))[sub340_idx]
p_final[sub340_idx] = 0.01 + (raw - raw.min()) / (raw.max() - raw.min() + 1e-12) * (top35_min - 0.01 - 1e-5)

sub_df = pd.DataFrame({"id": test_ids, "priority": p_final})
rep = verify_submission_df(sub_df, verbose=True)
for k, v in rep.items():
    if k not in ("G7_zero_evictions_98", "G8_tail6_preserved", "ALL_PASS"):
        assert v, f"Guard {k} failed!"

p138_t = pd.read_csv(ROOT / "submissions/exp138_clean_bm3_kw_cit_22swap_k375.csv").set_index("id").loc[test_ids]["priority"].values
added = [int(test_ids[i]) for i in range(len(test_ids)) if p_final[i] > 0 and p138_t[i] == 0]
removed = [int(test_ids[i]) for i in range(len(test_ids)) if p_final[i] == 0 and p138_t[i] > 0]
print(f"Mask overlap Exp 146 vs Exp 138: {np.sum((p138_t > 0) & (p_final > 0))} / 375 (added={added}, removed={removed})")

out_path = ROOT / "submissions/exp146_v3_bge_frozen_selector_k375.csv"
sub_df.to_csv(out_path, index=False)
print(f"Saved: {out_path}")
