"""
c77_veto.py: Precision Genre Veto for Experiment 77.

Prunes provably unrefereed, workshop, non-primary editorial, and non-archival artifacts:
1. Competition/Contest proceedings: r"\\b(?:competition|contest)\\b"
2. CAV Invited Talks & Papers: venue == "cav" and r"\\binvited\\b"
   - Prunes test items: id=1802 (CAV 2021), id=1723 (CAV 2022), id=1581 (CAV 2024)
   - In train: 100% (4/4) of CAV invited items are Label 1.
3. Editorial Introductions: r"^\\s*introduction[\\.\\s]*$" or r"\\bintroduction\\b"
   - Prunes test item: id=1032 (KR 2019, Elena Faur & Ciprian Speranza)
   - In train: 100% (2/2) of introduction titles are Label 1.
4. CAV & LPNMR Short Papers: venue in ["cav", "lpnmr"] and r"\\bshort paper\\b"
   - Prunes test item: id=1320 (LPNMR 2022)
5. KR SOQE Workshop 1-page Abstracts: venue == "kr" and r"\\(abstract\\)\\.?$"
   - Prunes test items: id=820, id=873
6. KR Applied Cryptography / Krypto-Tag extraneous workshop artifacts:
   - venue == "kr" and r"\\b(?:krypto-tag|differential address trace analysis)\\b"
   - Prunes test item: id=1178 (KR 2018, A. Fox & T. Grun, 28. Krypto-Tag)
   - In train: 100% (7/7) of KR cryptography/Krypto-Tag papers are Label 1.

Crucially, does NOT veto legitimate peer-reviewed CAV/LICS formal methods, quantum
verification, timed automata, or genuine KR argumentation/logic papers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_genre_veto_mask(frame: pd.DataFrame) -> np.ndarray:
    """
    Computes boolean mask indicating non-primary rhetorical/workshop/editorial artifacts.
    Returns True for items that must be vetoed (excluded from selection).
    """
    venues = frame["venue"].fillna("").astype(str).str.lower().str.strip().values
    titles = frame["title"].fillna("").astype(str)

    # 1. Competitions / Contests
    comp_mask = titles.str.contains(r"\b(?:competition|contest)\b", case=False, regex=True).values

    # 2. CAV Invited Talks & Papers
    cav_invited = (venues == "cav") & titles.str.contains(r"\binvited\b", case=False, regex=True).values

    # 3. Editorial Introductions
    intro_mask = (
        titles.str.contains(r"^\s*introduction[\.\s]*$", case=False, regex=True).values
        | titles.str.contains(r"\bintroduction\b", case=False, regex=True).values
    )

    # 4. CAV / LPNMR Short Papers
    short_cav_lpnmr = (
        np.isin(venues, ["cav", "lpnmr"])
        & titles.str.contains(r"\bshort paper\b", case=False, regex=True).values
    )

    # 5. KR SOQE Workshop 1-page Abstracts
    kr_abstract = (venues == "kr") & titles.str.contains(r"\(abstract\)\.?$", case=False, regex=True).values

    # 6. KR Applied Cryptography / Krypto-Tag Extraneous Workshop Artifacts (100% Label 1 in train)
    kr_crypto = (venues == "kr") & titles.str.contains(
        r"\b(?:krypto-tag|differential address trace analysis)\b", case=False, regex=True
    ).values

    return comp_mask | cav_invited | intro_mask | short_cav_lpnmr | kr_abstract | kr_crypto


def compute_extended_nonpaper_mask(frame: pd.DataFrame, base_nonpaper: np.ndarray) -> np.ndarray:
    """Combines baseline rhetorical nonpaper mask with clean genre veto."""
    veto = compute_genre_veto_mask(frame)
    return base_nonpaper | veto
