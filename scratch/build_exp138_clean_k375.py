"""Build & verify Exp 138: Clean Pure-y_norm Sub-340 (Octa + BGE-M3-FT-132 + N8_yn + KW_cal + Cit_VZ) on Exp 136's exact 22-swap K=375 mask."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scratch"))
import common_data as cd
from verify_10_guards import verify_submission_df

W = cd.load_workspace()
eval_df, te_df = W["train_eval_df"], W["clean_test"]
m_tr, m_te = W["meta_tr"], W["meta_te"]
y_g, y_p, eval_labels = W["y_gain"], W["y_pos"], W["eval_labels"]

has_kw_ev = m_tr["keywords"].fillna("").str.len().values > 2
has_kw_te = m_te["keywords"].fillna("").str.len().values > 2
has_au_ev = eval_df["authors"].fillna("").str.len().values > 2
has_au_te = te_df["authors"].fillna("").str.len().values > 2

def oof_tfidf_cal(tr_texts, te_texts, has_tr, has_te, target, alpha=8.0, ngram=(1,2), min_df=3, max_feat=4000):
    pd_ = np.zeros(len(y_g)); pc_ = np.zeros(len(y_g)); pt_ = np.zeros(len(te_texts))
    cd_c = np.zeros(len(y_g)); cc_c = np.zeros(len(y_g))
    for f in W["inputs"].folds:
        tr = np.array([W["global_to_eval"][x] for x in f.training if x in W["global_to_eval"]])
        va = np.array([W["global_to_eval"][x] for x in f.validation if x in W["global_to_eval"]])
        vec = TfidfVectorizer(min_df=min_df, max_features=max_feat, ngram_range=ngram, token_pattern=r"(?u)\b\w+\b")
        Xtr = vec.fit_transform(tr_texts[tr]); Xva = vec.transform(tr_texts[va]); Xte = vec.transform(te_texts)
        reg = Ridge(alpha=alpha).fit(Xtr, target[tr])
        vp, tp = reg.predict(Xva), reg.predict(Xte)
        vp[~has_tr[va]] = 0.0; tp[~has_te] = 0.0
        if f.seed in W["dev_seeds"]: pd_[va] += vp; cd_c[va] += 1
        else: pc_[va] += vp; cc_c[va] += 1
        pt_ += tp / 30.0
    pd_ /= cd_c; pc_ /= cc_c
    mu = pd_[has_tr].mean()
    pd_[has_tr] -= mu; pc_[has_tr] -= mu; pt_[has_te] -= mu
    return pd_, pc_, pt_

kw_tr = (m_tr["keywords"].fillna("") + " | " + m_tr["topics"].fillna("") + " | " + m_tr["crossref_container"].fillna("")).values
kw_te = (m_te["keywords"].fillna("") + " | " + m_te["topics"].fillna("") + " | " + m_te["crossref_container"].fillna("")).values
kw_d, kw_c, kw_t = oof_tfidf_cal(kw_tr, kw_te, has_kw_ev, has_kw_te, y_g, alpha=8.0)

cit_ev = np.log1p(pd.to_numeric(m_tr["unified_citation_count"], errors="coerce").fillna(0).values)
cit_te = np.log1p(pd.to_numeric(m_te["unified_citation_count"], errors="coerce").fillna(0).values)
for v in ["cav", "lics", "kr", "lpnmr"]:
    me = W["eval_venues"] == v; mt = W["test_venues"] == v
    m0, s0 = cit_ev[me].mean(), cit_ev[me].std() + 1e-6
    cit_ev[me] = (cit_ev[me] - m0) / s0; cit_te[mt] = (cit_te[mt] - m0) / s0

def fit_lr(Xd, Xc, Xt, C=0.15):
    pd_ = np.zeros(len(y_g)); pc_ = np.zeros(len(y_g)); pt_ = np.zeros(len(W["test_ids"]))
    cd_c = np.zeros(len(y_g)); cc_c = np.zeros(len(y_g))
    for f in W["inputs"].folds:
        tr = np.array([W["global_to_eval"][x] for x in f.training if x in W["global_to_eval"]])
        va = np.array([W["global_to_eval"][x] for x in f.validation if x in W["global_to_eval"]])
        Xmat = Xd if f.seed in W["dev_seeds"] else Xc
        sc = StandardScaler()
        clf = LogisticRegression(C=C, max_iter=1000).fit(sc.fit_transform(Xmat[tr]), y_p[tr])
        vp, tp = clf.predict_proba(sc.transform(Xmat[va]))[:, 1], clf.predict_proba(sc.transform(Xt))[:, 1]
        if f.seed in W["dev_seeds"]: pd_[va] += vp; cd_c[va] += 1
        else: pc_[va] += vp; cc_c[va] += 1
        pt_ += tp / 30.0
    return pd_/cd_c, pc_/cc_c, pt_

jp_old_d, jp_old_c, jp_old_t = fit_lr(W["d"]["X_old"], W["c"]["X_old"], W["t"]["X_old"], C=0.15)

# Test LightGBM on Sub-340 clean features
def make_X(m, kw, cit):
    return np.column_stack([
        m["octa"], m["bm3_g"], m["n8"], m["sp130_g"], m["bg130_g"], m["hyb"], m["gq"],
        m["m_g"], m["s117_g"], m["sci_g"], m["mod_g"], m["mp_g"], m["rob_g"],
        m["bge_r"], m["atf"], m["velo"], m["refs"], m["flags"], kw, cit,
    ])
Xd, Xc, Xt = make_X(W["d"], kw_d, cit_ev), make_X(W["c"], kw_c, cit_ev), make_X(W["t"], kw_t, cit_te)
lgb_d = np.zeros(len(y_g)); lgb_c = np.zeros(len(y_g)); lgb_t = np.zeros(len(W["test_ids"]))
cd_c = np.zeros(len(y_g)); cc_c = np.zeros(len(y_g))
sel_d = W["pri98_dev"] > 0; t35_d = set(np.argsort(-W["pri98_dev"])[:35].tolist())
sel_c = W["pri98_conf"] > 0; t35_c = set(np.argsort(-W["pri98_conf"])[:35].tolist())
for f in W["inputs"].folds:
    tr = np.array([W["global_to_eval"][x] for x in f.training if x in W["global_to_eval"]])
    va = np.array([W["global_to_eval"][x] for x in f.validation if x in W["global_to_eval"]])
    is_d = f.seed in W["dev_seeds"]
    Xmat = Xd if is_d else Xc
    sel = sel_d if is_d else sel_c; t35 = t35_d if is_d else t35_c
    tr_sub = np.array([i for i in tr if sel[i] and (i not in t35)])
    reg = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.03, max_depth=3, num_leaves=7,
                            min_child_samples=40, subsample=0.8, colsample_bytree=0.7,
                            reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1)
    reg.fit(Xmat[tr_sub], y_g[tr_sub])
    vp, tp = reg.predict(Xmat[va]), reg.predict(Xt)
    if is_d: lgb_d[va] += vp; cd_c[va] += 1
    else: lgb_c[va] += vp; cc_c[va] += 1
    lgb_t += tp / 30.0
lgb_d /= cd_c; lgb_c /= cc_c

rng = np.random.default_rng(2026)
draws = np.asarray([np.sort(np.concatenate([rng.choice(np.flatnonzero(W["eval_venues"] == v), k, replace=False) for v, k in (("cav", 110), ("lics", 94), ("kr", 75), ("lpnmr", 19))])) for _ in range(1000)], dtype=np.int64)

def make_eval(pri_base, sw_sc, rank_sc, nl=40, nc=34):
    sel = pri_base > 0; unsel = (~sel) & (~W["veto_eval"])
    top35 = np.argsort(-pri_base)[:35]; top35_set = set(top35.tolist()); top35_min = pri_base[top35].min()
    new_mask = sel.copy()
    for ven, n_sw in [("lics", nl), ("cav", nc)]:
        cin = sorted([i for i in np.flatnonzero(sel) if (i not in top35_set) and (W["eval_venues"][i] == ven)], key=lambda i: sw_sc[i])
        cout = sorted([i for i in np.flatnonzero(unsel) if W["eval_venues"][i] == ven], key=lambda i: -sw_sc[i])
        new_mask[cin[:n_sw]] = False; new_mask[cout[:n_sw]] = True
    p_out = np.zeros_like(pri_base); p_out[top35] = pri_base[top35]
    sub_idx = np.flatnonzero(new_mask & (~np.isin(np.arange(len(pri_base)), top35)))
    raw = rank_sc(sub_idx)
    p_out[sub_idx] = 0.01 + (raw - raw.min()) / (raw.max() - raw.min() + 1e-12) * (top35_min - 0.01 - 1e-5)
    return p_out

def bwr(pc, pr):
    w = 0
    for d in draws:
        yd = eval_labels[d]; trd = int((yd > 1).sum())
        if cd.calc_metric(yd, pc[d], trd)[0] > cd.calc_metric(yd, pr[d], trd)[0]: w += 1
    return w / len(draws)

p136_d = make_eval(W["pri98_dev"], jp_old_d, lambda i: (0.85*cd.zsub(W["d"]["octa"], i) + 0.15*cd.zsub(W["d"]["n8"], i))[i])
p136_c = make_eval(W["pri98_conf"], jp_old_c, lambda i: (0.85*cd.zsub(W["c"]["octa"], i) + 0.15*cd.zsub(W["c"]["n8"], i))[i])
s136 = 0.5*(cd.calc_metric(eval_labels, p136_d, W["total_rel"])[0] + cd.calc_metric(eval_labels, p136_c, W["total_rel"])[0])

for nm, w_lgb in [("No LGBM: 0.62o+0.12b+0.16n+0.05k+0.05c", 0.0),
                  ("LGBM 15%", 0.15), ("LGBM 25%", 0.25)]:
    def fn(m, kw, cit, lgb_arr, i):
        base = (0.62*cd.zsub(m["octa"], i) + 0.12*cd.zsub(m["bm3_g"], i) + 0.16*cd.zsub(m["n8"], i)
                + 0.05*cd.zsub(kw, i) + 0.05*cd.zsub(cit, i))[i]
        return (1-w_lgb)*base + w_lgb*cd.zsub(lgb_arr, i)[i]
    pd_ = make_eval(W["pri98_dev"], jp_old_d, lambda i: fn(W["d"], kw_d, cit_ev, lgb_d, i))
    pc_ = make_eval(W["pri98_conf"], jp_old_c, lambda i: fn(W["c"], kw_c, cit_ev, lgb_c, i))
    sd, sc = cd.calc_metric(eval_labels, pd_, W["total_rel"])[0], cd.calc_metric(eval_labels, pc_, W["total_rel"])[0]
    wrd, wrc = bwr(pd_, p136_d), bwr(pc_, p136_c)
    print(f"  {nm:42s}: CV={0.5*(sd+sc):.6f} ({sd:.6f}/{sc:.6f}) D136={0.5*(sd+sc)-s136:+.6f} | WR={wrd:.1%}/{wrc:.1%}")

# Build Exp 138 candidate: exact Exp 136 mask + 0.62*Octa + 0.12*bm3_132 + 0.16*N8 + 0.05*kw_cal + 0.05*cit_vz (K=375)
locks = {1281, 1082, 1083, 1185, 1207, 1305, 1343, 1393}
tail6_ids = {2381, 2641, 1937, 2420, 2262, 2205}
ord98 = np.argsort(-W["p_t_98"])
top35_idx = ord98[:35]; top35_set = set(top35_idx.tolist())
top35_min = W["p_t_98"][top35_idx].min()

sel_t = (W["p_t_120"] > 0).copy(); unsel_t = (~sel_t) & (~W["veto_test"])
new_mask = sel_t.copy()
for ven, n_sw in [("lics", 12), ("cav", 10)]:
    cin = sorted([i for i in np.flatnonzero(sel_t) if (W["test_venues"][i]==ven) and (i not in top35_set) and (int(W["test_ids"][i]) not in locks) and (int(W["test_ids"][i]) not in tail6_ids)], key=lambda i: jp_old_t[i])
    cout = sorted([i for i in np.flatnonzero(unsel_t) if W["test_venues"][i]==ven], key=lambda i: -jp_old_t[i])
    new_mask[cin[:n_sw]] = False; new_mask[cout[:n_sw]] = True

p_final = np.zeros(len(W["test_ids"]), dtype=np.float64)
p_final[top35_idx] = W["p_t_98"][top35_idx]
sub340_idx = np.flatnonzero(new_mask & (~np.isin(np.arange(len(W["test_ids"])), top35_idx)))
assert len(sub340_idx) == 340
raw = (0.62*cd.zsub(W["t"]["octa"], sub340_idx) + 0.12*cd.zsub(W["t"]["bm3_g"], sub340_idx)
       + 0.16*cd.zsub(W["t"]["n8"], sub340_idx) + 0.05*cd.zsub(kw_t, sub340_idx)
       + 0.05*cd.zsub(cit_te, sub340_idx))[sub340_idx]
p_final[sub340_idx] = 0.01 + (raw - raw.min()) / (raw.max() - raw.min() + 1e-12) * (top35_min - 0.01 - 1e-5)

sub_df = pd.DataFrame({"id": W["test_ids"], "priority": p_final})
rep = verify_submission_df(sub_df, verbose=True)
for k, v in rep.items():
    if k not in ("G7_zero_evictions_98", "G8_tail6_preserved", "ALL_PASS"):
        assert v, f"Guard {k} failed!"

p136_t = pd.read_csv(ROOT / "submissions/exp136_22swap_unpinned_tail_octa_n8yn_k375.csv").set_index("id").loc[W["test_ids"]]["priority"].values
print(f"Mask overlap with Exp 136: {np.sum((p136_t > 0) & (p_final > 0))} / 375")
out_path = ROOT / "submissions/exp138_clean_bm3_kw_cit_22swap_k375.csv"
sub_df.to_csv(out_path, index=False)
print(f"Saved: {out_path}")
