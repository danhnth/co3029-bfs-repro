"""Recover Exp138's extended tail, rerank it using frozen SPECTER2 scores, audit SHA-256."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = {
    "136": "exp136_22swap_unpinned_tail_octa_n8yn_k375.csv",
    "146": "exp146_v3_bge_frozen_selector_k375.csv",
    "rank10": "exp138_specter2_retrieve_rank10.csv",
}
DIGEST = {
    "136": "28a3774e831866288e0ff30fc0b4d75904a47021818b8b568067ed6ae6547cf7",
    "146": "116c70f648f39010b31b71b8ae8790edbc1421e62df4cc75010fa3794e04f59f",
    "rank10": "fae7aafc3c0d3f4cec68794dfbf93e993932c8a83f21060dff72bfa344b947e7",
    "tail_signals.npz": "4b0437192b5d2b18578942a4f892cfd53781852b7807bf7ae9941e00031e8efb",
    "retrieval_scores.npz": "7f549cbedb88e89d813c8b1b92df94831ce62d272126b0ba719700c6783b2349",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def audited(path, key):
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == DIGEST[key], f"SHA-256 mismatch: {path}")
    return payload


def inputs(folder):
    raw = audited(folder / NAMES["136"], "136")
    reader = csv.DictReader(StringIO(raw.decode("utf-8-sig")))
    require(reader.fieldnames == ["id", "priority"], "Bad Exp136 header")
    rows = list(reader)
    ids = np.array([r["id"] for r in rows])
    p = np.array([float(r["priority"]) for r in rows])
    require(len(set(ids)) == len(ids) == 596, "Expected 596 unique IDs")
    require(np.isfinite(p).all() and (p >= 0).all(), "Invalid priorities")
    require((p > 0).sum() == len(np.unique(p[p > 0])) == 375, "Bad K or ties")
    return ids, p


def signals(name):
    path = HERE / name
    audited(path, name)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def order(ids, p):
    i = np.flatnonzero(p > 0)
    return i[np.lexsort((ids[i], -p[i]))]


def z(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def rebuild_base(ids, p136):
    """Only the membership and the top 35 priorities are shared with Exp136."""
    features = signals("tail_signals.npz")
    require(np.array_equal(ids, features["ids"]), "Misaligned Test IDs")
    p = np.zeros_like(p136)
    head = order(ids, p136)[:35]
    p[head] = p136[head]
    tail = np.flatnonzero((p136 > 0) & (p == 0))
    require(tail.size == 340, "Unexpected size of tail")
    # Preserve float32 standardization of BGE-M3 from the original builder.
    raw = (.62 * z(features["octa"][tail])
           + .12 * z(features["bge_m3"][tail]).astype(np.float64)
           + .16 * z(features["n8"][tail])
           + .05 * z(features["keyword"][tail])
           + .05 * z(features["citation"][tail]))
    unit = (raw - raw.min()) / (raw.max() - raw.min() + 1e-12)
    p[tail] = .01 + unit * (p[head].min() - .01 - 1e-5)
    return p


def rerank(ids, base):
    data = signals("retrieval_scores.npz")
    require(np.array_equal(ids[base > 0], data["ids"]), "Mismatched retrieval IDs")
    q = data["q"]
    require(q.shape == (375, 4) and np.isfinite(q).all(), "Missing/invalid ordinal scores")
    require(((0 <= q) & (q <= 1)).all() and (np.diff(q, axis=1) <= 0).all(), "Not cumulative")
    gain = np.zeros_like(base)
    gain[base > 0] = q.mean(axis=1)
    before = order(ids, base)
    alt_rank = np.argsort(np.lexsort((ids[before], -gain[before])))
    combined = .90 * np.arange(len(before)) + .10 * alt_rank
    after = before[np.lexsort((ids[before], combined))]
    out = np.zeros_like(base)
    out[after] = base[before]
    require(np.array_equal(out > 0, base > 0), "Membership changed")
    require(np.array_equal(np.sort(out), np.sort(base)), "Priorities changed")
    return out, int(np.count_nonzero(before != after))


def serialize(ids, p):
    s = StringIO(newline="")
    writer = csv.writer(s, lineterminator="\r\n")
    writer.writerow(["id", "priority"])
    writer.writerows((i, format(x, ".17g")) for i, x in zip(ids, p, strict=True))
    return s.getvalue().encode("utf-8")


def generate(folder, verify_three=False):
    folder = folder.resolve()
    target = folder / NAMES["rank10"]
    require(folder != (HERE / "reference").resolve(), "Never overwrite a reference")
    ids, source = inputs(folder)
    if verify_three:
        audited(folder / NAMES["146"], "146")
    base = rebuild_base(ids, source)
    p, moved = rerank(ids, base)
    payload = serialize(ids, p)
    require(sha256(payload).hexdigest() == DIGEST["rank10"], "rank10 mismatch; no file written")
    # Keep reruns idempotent; never replace a caller's different output.
    if target.exists():
        audited(target, "rank10")
    else:
        with target.open("xb") as out:
            out.write(payload)
    audited(target, "rank10")
    if verify_three:
        audited(HERE / "reference" / NAMES["rank10"], "rank10")
        print("SHA-256 OK: Exp136, Exp146 v3, Exp138 retrieval rank10 (3/3)")
    print(f"{target.name}: n=596 K=375 moved_vs_exp138={moved} sha256={DIGEST['rank10']}")
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("output"),
                     help="Directory where the existing reproduce.py wrote Exp136 and Exp146")
    cli.add_argument("--verify-three", action="store_true", help="Also verify Exp146 and archived rank10")
    args = cli.parse_args()
    generate(args.output, args.verify_three)
