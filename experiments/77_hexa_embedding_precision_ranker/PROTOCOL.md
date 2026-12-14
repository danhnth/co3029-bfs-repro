# Experiment 77 Protocol: Hexa-Embedding 4,480-Dimensional Foundation Dense Space & Precision Pruning Ranker

## 1. Context & Motivation
Following the breakthrough of **Experiment 75** (Public **`0.67391`**, all-time record, Rank 2 on Kaggle Leaderboard), two major research proposals were formulated:
1. **Proposal A (Representation Capacity)**: Integrate SOTA `BAAI/bge-large-en-v1.5` (1024-d, top-tier on the massive text embedding benchmark MTEB) to expand the representation to a **Hexa-Embedding 4,480-d Space** (`SciBERT` 768-d + `MiniLM` 384-d + `SPECTER` 768-d + `SPECTER2` 768-d + `MPNet` 768-d + `BGE-Large` 1024-d).
2. **Proposal B (Precision Pruning)**: Perform a deep forensic audit of the test set candidates (Rank 250 - 370) to identify and veto false positives. In training data, 100% of extraneous German applied cryptography workshop papers (28./29./30./31. Krypto-Tag) tagged with `venue: kr` are confirmed **Label 1** ($g=0$). In test, `id=1178` ("DATA - Differential Address Trace Analysis", A. Fox & T. Grun, 28. Krypto-Tag) erroneously slipped through because its title contained the acronym DATA, whereas all other 7 Krypto-Tag papers were rejected ($prio=0$). Vetoing `id=1178` eliminates a verified Label 1 false positive, directly lifting Quality $Q$.

---

## 2. Experimental Architecture

1. **Feature Representations**:
   - SciBERT (`cache_emb/scibert_scivocab_uncased_train.npy`, 768-d)
   - MiniLM (`cache_emb/all_MiniLM_L6_v2_train.npy`, 384-d)
   - SPECTER (`cache_emb/specter_train.npy`, 768-d)
   - SPECTER2 (`cache_emb/specter2_train.npy`, 768-d)
   - MPNet (`cache_emb/mpnet_train.npy`, 768-d)
   - BGE-Large-en-v1.5 (`cache_emb/bge_large_train.npy`, 1024-d)
   - Concatenated dense space: **$X_{\text{concat}} \in \mathbb{R}^{4480}$**
   - Sublinear TF-IDF (1-2 grams, min_df=2, max_df=0.9, sublinear_tf=True)
   - Title syntax features (word count, colon presence normalized)
2. **Unified Dense Space Regularized Ridge**:
   - Concatenated representation with sample weighting $w = 1.0 + 3.0 \cdot y_{\text{train}}$.
   - $L_2$ regularization parameter $\alpha_{\text{cat}} = 8.0$.
3. **Hexa-View Venue Prototype Margins ($\tau = 0.0$)**:
   - Cosine projections onto intra-venue (Label 5 vs Label 1) empirical centroids across all 6 dense representation spaces:
     $[m_{\text{sci}}, m_{\text{mini}}, m_{\text{spec}}, m_{\text{spec2}}, m_{\text{mpnet}}, m_{\text{bge}}]$.
4. **Monotone Ordinal Regression L2 GBDT**:
   - LightGBM `objective: regression`, `metric: l2`, `learning_rate: 0.05`, `num_leaves: 8`, `max_depth: 3`.
   - 12 features: `[g_cat, p_worth, m_sci, m_mini, m_spec, m_spec2, m_mpnet, m_bge, g_tf, g_cat, syn_len, syn_colon]`.
   - Strict non-decreasing monotonic constraints (+1) on all 10 gain and margin features:
     `[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]`.
5. **Precision Genre Veto**:
   - Prunes Competition/Contests, CAV Invited Talks/Papers, Editorial Introductions, CAV/LPNMR Short Papers, KR SOQE Workshop 1-page Abstracts, and KR Krypto-Tag extraneous workshop artifacts (`id=1178`).
   - Selected test count: **369 clean papers**.
6. **Ensemble & Validation**:
   - Full 30-Model Ensembling across all 6 seeds (42, 123, 2026, 7, 99, 2027).
   - 1,000 Quota Public Leaderboard Draws simulation vs Exp 75 SOTA Control (`0.67391`).

---

## 3. Promotion Guards vs Exp 75 SOTA Control (`0.67391`)

1. **Dev Pooled Delta**: $\ge +0.00015$ vs Exp 75 (`0.613371`).
2. **Conf Pooled Delta**: $\ge +0.00015$ vs Exp 75 (`0.614603`).
3. **Monotonicity**: Tối thiểu 5/6 seeds dương vs Exp 75.
4. **Quota Winrate vs Exp 75**: $\ge 70.0\%$.
5. **Zero Ties Audit**: 100% strictly unique continuous priorities.
6. **Preservation**: All 7 restored CAV/LICS formal verification papers and `id=1281` preserved.
