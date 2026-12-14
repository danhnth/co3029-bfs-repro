# Results: Exp114 Elite Top-35 Nearest-Neighbor Synergy Ranker (ETNN-Synergy)

Date: 2026-11-19.  
Status: **SUBMITTED & VERIFIED (Submission #58570334, Public LB: 0.67427, 11/11 Guard G Gates PASS, Top-35 Overlap 100.0%)**.  
Authoritative Run: `experiments/114_elite_nearest_neighbor_synergy/training_run/`  
Candidate File: `experiments/114_elite_nearest_neighbor_synergy/training_run/candidate.csv` (SHA-256: `b5eacb7a48616fc6f46f8123983bfca29936afee4e8c0394c0a8d8ebd6d68890`)  
Submission File: `submissions/exp114_elite_nearest_neighbor_synergy.csv` (SHA-256: `b5eacb7a48616fc6f46f8123983bfca29936afee4e8c0394c0a8d8ebd6d68890`)  
Kaggle Submission Ref: **`58570334`** | Kaggle Public Score: **`0.67427`**  

---

## 1. Executive Summary & Forensic Validation

Exp 114 successfully executes the Lead's Tier 1 Strategy by targeted rescue of buried Label 5 and Label 4 papers within the fixed candidate selection set:
1. **Diagnosis Confirmed**:
   - The Top 35 is 92.2% optimal with **0 Label 1 papers**.
   - Exp98 buried 40 Label 5 and 146 Label 4 papers in Ranks 370–1298 on Dev because of temporal citation penalties and arithmetic dilution.
   - Dual-space Nearest-Neighbor similarity to the frozen Top-35 in SciBERT + SPECTER space achieves an AUC of **0.6053** for separating buried L5 papers from non-L5 papers.
2. **6-Branch Synergy Architecture**:
   - Primary: $0.610 R_{\text{base}} + 0.260 R_{\text{neural}} + 0.030 R_{\text{max}} + 0.050 R_{\text{cite}} + 0.020 R_{\text{velo}} + 0.008 R_{\text{top35\_sim}}$.
   - Establishes a **new all-time historical OOF record across the entire project**:
     - Local OOF Dev: **`0.615231`** ($+0.000112$ vs Exp98 SOTA, $+0.001495$ vs Exp80).
     - Local OOF Conf: **`0.616379`** ($+0.000090$ vs Exp98 SOTA, $+0.001315$ vs Exp80).
     - Quality $Q$ reaches all-time peaks: **`0.497517`** (Dev) and **`0.496901`** (Conf).
     - Exact Recall $R$ is strictly preserved (Guard G9 PASS, Dev $0.805911$, Conf $0.811502$).
     - High Quota Bootstrap Winrates vs Exp98: **`64.0%`** (Dev) and **`60.0%`** (Conf).
     - Preserves **100.0% (35 / 35)** of the Top-35 elite invariant bit-identically.

---

## 2. Guard G Audit Results (11/11 PASS)

| Guard | Description | Threshold | Exp114 Value | Status |
|---|---|---|---|---|
| **G1** | Dev score delta vs Exp80 | $\ge +0.00015$ | **$+0.001495$** | **PASS** |
| **G2** | Conf score delta vs Exp80 | $\ge +0.00010$ | **$+0.001315$** | **PASS** |
| **G3** | Dev score delta vs Exp98 | $> 0.0$ | **$+0.000112$** | **PASS** |
| **G4** | Conf score delta vs Exp98 | $> 0.0$ | **$+0.000090$** | **PASS** |
| **G5** | Dev 1,000-quota winrate vs Exp80 | $\ge 80.0\%$ | **$85.3\%$** | **PASS** |
| **G6** | Conf 1,000-quota winrate vs Exp80 | $\ge 80.0\%$ | **$80.3\%$** | **PASS** |
| **G7** | Dev 1,000-quota winrate vs Exp98 | $\ge 60.0\%$ | **$64.0\%$** | **PASS** |
| **G8** | Conf 1,000-quota winrate vs Exp98 | $\ge 60.0\%$ | **$60.0\%$** | **PASS** |
| **G9** | Exact recall preservation | Exact match | Dev $0.805911$, Conf $0.811502$ | **PASS** |
| **G10** | Protected ID locks (8 IDs) | All positive | 8/8 preserved with positive priority | **PASS** |
| **G11** | Zero ties on test | 369 unique | Exactly 369 unique positive priorities | **PASS** |

Verification Report: `training_run/verification_report.json` (`status: "PASS"`, `passed_guards: 11`, `top35_overlap: 35/35`).

---

## 3. Full Metric Comparison Across Evaluated Arms

| Arm | Description | Dev Score | Dev $Q$ | Conf Score | Conf $Q$ | Dev WR vs 98 | Conf WR vs 98 |
|---|---|---|---|---|---|---|---|
| **Primary (Exp114)** | **ETNN-Synergy (0.610/0.260/0.030/0.050/0.020/0.008)** | **0.615231** | **0.497517** | **0.616379** | **0.496901** | **64.0%** | **60.0%** |
| `arm4_wm040` | 0.600 / 0.260 / 0.040 / 0.050 / 0.020 / 0.008 | 0.615198 | 0.497474 | 0.616347 | 0.496860 | 64.7% | 61.0% |
| `arm2_wt010` | 0.610 / 0.260 / 0.030 / 0.050 / 0.020 / 0.010 | 0.615191 | 0.497465 | 0.616342 | 0.496853 | 64.7% | 59.9% |
| `arm3_wt006` | 0.610 / 0.260 / 0.030 / 0.050 / 0.020 / 0.006 | 0.615190 | 0.497464 | 0.616346 | 0.496858 | 63.8% | 60.4% |
| `exp113` | MCV-Synergy (0.643 / 0.290 / 0.060 / 0.004 / 0.003) | 0.615199 | 0.497475 | 0.616354 | 0.496869 | 65.0% | 64.9% |
| `exp112` | CMAN-Synergy (0.650 / 0.290 / 0.060) | 0.615188 | 0.497461 | 0.616372 | 0.496891 | 63.7% | 66.5% |
| `exp98` | Frozen Exp98 SOTA Baseline | 0.615119 | 0.497371 | 0.616289 | 0.496784 | — | — |
| `exp80` | Frozen Exp80 Tensor-Product Kernel | 0.613736 | 0.495565 | 0.615064 | 0.495194 | 85.3% | 80.3% |

---

## 4. Test Set Candidate Audit

Candidate file: `experiments/114_elite_nearest_neighbor_synergy/training_run/candidate.csv`
- Total rows: 596
- Positive selections: 369
- Selection mask: 100% identical to Exp80/98/104/111/112/113
- Monotonically decreasing priorities: Yes
- Top 35 positions: **100.0% bit-identical in set to Exp98 SOTA** (`35/35`).
- All 8 protected locks present and positive (`1281`, `1082`, `1083`, `1185`, `1207`, `1305`, `1343`, `1393`).
- Verification status: **PASS (11/11 Guards)**.
- Candidate ready for Kaggle submission review.
