"""Strict 10-Guard Verification Suite for CO3029 assignment-data-mining-261."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/18_lever_ab"))
sys.path.insert(0, str(ROOT / "experiments/77_hexa_embedding_precision_ranker"))

from data import load_clean_test
from c77_veto import compute_genre_veto_mask

TAIL6_IDS = [2381, 2641, 1937, 2420, 2262, 2205]
PROTECTED_LOCKS = [1281, 1082, 1083, 1185, 1207, 1305, 1343, 1393]

def verify_submission_df(sub_df: pd.DataFrame, verbose: bool = True) -> dict:
    clean_test = load_clean_test(ROOT / "downloads/assignment-data-mining-261/Test.csv")
    test_ids = clean_test["id"].values.astype(int)
    veto_mask = compute_genre_veto_mask(clean_test)

    df98 = pd.read_csv(ROOT / "submissions/exp98_tensor_neural_synergy_ranker.csv").set_index("id")
    df120 = pd.read_csv(ROOT / "submissions/exp120_quad_transformer_zero_eviction_k375.csv").set_index("id")

    p_cand = sub_df.set_index("id").loc[test_ids]["priority"].values
    p_98 = df98.loc[test_ids]["priority"].values
    p_120 = df120.loc[test_ids]["priority"].values

    ord_cand = np.argsort(-p_cand)
    ord_98 = np.argsort(-p_98)
    top35_cand = test_ids[ord_cand[:35]]
    top35_98 = test_ids[ord_98[:35]]

    # Guard checks
    g1 = len(sub_df) == 596 and list(sub_df.columns) == ["id", "priority"] and np.array_equal(sub_df["id"].values.astype(int), clean_test["id"].values.astype(int))
    pos_mask = p_cand > 0
    g2 = int(pos_mask.sum()) == 375
    g3 = int((p_cand == 0).sum()) == 221
    g4 = len(np.unique(p_cand[pos_mask])) == 375
    g5 = set(top35_cand.tolist()) == set(top35_98.tolist())
    g6 = np.array_equal(top35_cand, top35_98)
    g7 = bool(np.all(p_cand[p_98 > 0] > 0))
    ord_120 = np.argsort(-p_120)
    tail_cand = test_ids[ord_cand[369:375]].tolist()
    tail_120 = test_ids[ord_120[369:375]].tolist()
    g8 = (tail_cand == tail_120) and (set(tail_cand) == set(TAIL6_IDS)) and bool(np.allclose(p_cand[ord_cand[369:375]], p_120[ord_120[369:375]]))
    locks_map = dict(zip(test_ids, p_cand))
    g9 = all(locks_map[lid] > 0 for lid in PROTECTED_LOCKS)
    g10 = not bool(np.any(pos_mask & veto_mask))

    results = {
        "G1_rows_596": g1,
        "G2_pos_375": g2,
        "G3_zero_221": g3,
        "G4_unique_375": g4,
        "G5_top35_set": g5,
        "G6_top35_order": g6,
        "G7_zero_evictions_98": g7,
        "G8_tail6_preserved": g8,
        "G9_protected_8_locks": g9,
        "G10_zero_veto": g10,
    }
    passed = sum(results.values())
    if verbose:
        print(f"=== 10 STRICT GUARDS AUDIT ({passed}/10 PASS) ===")
        for k, v in results.items():
            print(f"  {k:24s}: {'PASS' if v else 'FAIL'}")
    results["ALL_PASS"] = (passed == 10)
    return results

if __name__ == "__main__":
    p = ROOT / "submissions/exp128_hepta_velocity_synergy_k375.csv"
    df = pd.read_csv(p)
    res = verify_submission_df(df, verbose=True)
    assert res["ALL_PASS"]
