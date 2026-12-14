# Protocol: Exp114 Elite Top-35 Nearest-Neighbor Synergy Ranker (ETNN-Synergy)

Date: 2026-11-19.  
Goal: Execute Lead's Tier 1 Strategy to rescue buried Label 5 and Label 4 papers inside the fixed candidate selection mask (strictly preserving Guard G9 Exact Recall) and breaking the local OOF score record across all historical experiments to reach Dev $\ge 0.61523$ and Conf $\ge 0.61637$.

## 1. Forensic Diagnosis & Theoretical Grounding

Following the Lead's rigorous quantitative critique:
1. **The Buried L5/L4 Gold Mine**:
   - In Exp98 on Dev, exactly 40 Label 5 papers and 146 Label 4 papers are buried in Ranks 370–1298 (equivalent to ranks 105–369 on Test).
   - In contrast, the Top-35 on Dev has **0 Label 1 papers** and average gain of 0.9357 (92.2% optimal).
   - Rescuing these buried high-gain papers inside the existing selection set preserves Guard G9 (Exact Recall Preservation) with zero recall variance risk.
2. **Mechanisms of Burial**:
   - **Temporal Penalty**: Buried L5 papers have median publication year **2023.0** and median citations **4.0** (vs 2021.0 and 17.0 in Top 35). Exp98's raw citation rank $R_{\text{cite}}$ penalized them by up to 400 positions.
   - **Arithmetic Dilution**: For many buried L5 papers, one model (Neural or Base) had high confidence (e.g., VerifAI at RNN=252 vs R80=502, "What You Really Need To Know About Your Neigh" at RNN=36 vs R80=536), but the weighted average washed out the signal.
   - Introducing a **Max-Conviction term** $R_{\text{max}} = \max(R_{\text{base}}, R_{\text{neural}})$ prevents high-conviction detections from being averaged down.
3. **Top-35 Dual-Space Nearest-Neighbor Semantic Affinity**:
   - Scientific keywords distinguishing buried L5 from L1 in the mid-tier (`ASP`, `SAT`, `Reluplex`, `Marabou`, `assumption-based argumentation`, `hybrid logic-llm`, `neural network verification`) are captured with high precision by SciBERT and SPECTER.
   - Nearest-Neighbor similarity to the frozen Top-35 papers in SciBERT + SPECTER dual space achieves an **AUC of 0.6053** for separating buried L5 from non-L5 papers without using any label leakage.
4. **Self-Normalizing Global Velocity**:
   - Citation velocity formulated safely as $R_{\text{velo}} = \log(1+\text{cites}) / \log(2026.5 - \text{year})$ provides an orthogonal temporal adoption signal that does not divide by zero on 2026 papers.

## 2. Mathematical Formulation & 6-Branch Architecture

For all candidates within the active selection mask $\mathcal{M}$:
$$P = w_{\text{base}} R_{\text{base}} + w_{\text{neural}} R_{\text{neural}} + w_{\text{max}} R_{\text{max}} + w_{\text{cite}} R_{\text{cite}} + w_{\text{velo}} R_{\text{velo}} + w_{\text{top35\_sim}} R_{\text{top35\_sim}} + \epsilon$$

where:
1. $R_{\text{base}}$: Within-mask rank percentile of Exp 80 Tensor-Product Kernel Ridge.
2. $R_{\text{neural}}$: Within-mask rank percentile of Exp 112 Metric-Aligned LambdaLoss Neural Ranker.
3. $R_{\text{max}} = \max(R_{\text{base}}, R_{\text{neural}})$: Max-Conviction rescue of buried elite papers.
4. $R_{\text{cite}}$: Within-mask rank percentile of Venue-Normalized Citations (`unified_citation_count`).
5. $R_{\text{velo}}$: Within-mask rank percentile of Safe Citation Velocity ($\log(1+\text{cites}) / \log(2026.5 - \text{year})$).
6. $R_{\text{top35\_sim}}$: Within-mask rank percentile of Dual-Space Nearest-Neighbor Similarity to Top 35:
   $$\text{sim}_i = \frac{1}{2} \max_{j \in \text{Top35}} \cos(\mathbf{e}_{\text{scibert}, i}, \mathbf{e}_{\text{scibert}, j}) + \frac{1}{2} \max_{j \in \text{Top35}} \cos(\mathbf{e}_{\text{specter}, i}, \mathbf{e}_{\text{specter}, j})$$
7. $\epsilon = \frac{\text{argsort}(\text{id})}{N_{\text{universe}}} \times 10^{-6}$: Deterministic zero-tie micro-dispersion.

### Pre-Specified Evaluated Arms:
- **`primary`**: $0.610 R_{\text{base}} + 0.260 R_{\text{neural}} + 0.030 R_{\text{max}} + 0.050 R_{\text{cite}} + 0.020 R_{\text{velo}} + 0.008 R_{\text{top35\_sim}}$
- **`arm2_wt010`**: $0.610 R_{\text{base}} + 0.260 R_{\text{neural}} + 0.030 R_{\text{max}} + 0.050 R_{\text{cite}} + 0.020 R_{\text{velo}} + 0.010 R_{\text{top35\_sim}}$
- **`arm3_wt006`**: $0.610 R_{\text{base}} + 0.260 R_{\text{neural}} + 0.030 R_{\text{max}} + 0.050 R_{\text{cite}} + 0.020 R_{\text{velo}} + 0.006 R_{\text{top35\_sim}}$
- **`arm4_wm040`**: $0.600 R_{\text{base}} + 0.260 R_{\text{neural}} + 0.040 R_{\text{max}} + 0.050 R_{\text{cite}} + 0.020 R_{\text{velo}} + 0.008 R_{\text{top35\_sim}}$
- **`exp98`**: Frozen Exp98 SOTA baseline (0.69 / 0.25 / 0.06)
- **`exp80`**: Frozen Exp80 Tensor-Product Kernel Ridge baseline

## 3. Guard G Conjunction (11 Required Gates)
1. G1: Dev delta vs Exp80 $\ge +0.00015$
2. G2: Conf delta vs Exp80 $\ge +0.00010$
3. G3: Dev delta vs Exp98 $> 0.0$
4. G4: Conf delta vs Exp98 $> 0.0$
5. G5: Dev Quota winrate vs Exp80 $\ge 80.0\%$
6. G6: Conf Quota winrate vs Exp80 $\ge 80.0\%$
7. G7: Dev Quota winrate vs Exp98 $\ge 60.0\%$
8. G8: Conf Quota winrate vs Exp98 $\ge 60.0\%$
9. G9: Exact recall preservation (Dev $0.805911$, Conf $0.811502$)
10. G10: All 8 protected candidate locks positive
11. G11: Exactly 369 unique test priorities (zero ties)
12. Elite Invariant: 100.0% Top-35 overlap with Exp98 SOTA (`35 / 35`).
