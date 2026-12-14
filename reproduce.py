"""Universal cross-platform reproduction script (Windows & macOS).

Runs Exp 136 and Exp 146 build scripts using cached model outputs and verifies
submission schema and SHA-256 hashes against the values reported in the report.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

TARGETS = [
    {
        "name": "Exp 136 (Main submission #59081361)",
        "script": ROOT / "scratch" / "build_exp136_22swap_unpinned_tail_n8yn_k375.py",
        "output": ROOT / "submissions" / "exp136_22swap_unpinned_tail_octa_n8yn_k375.csv",
        "sha256": "28a3774e831866288e0ff30fc0b4d75904a47021818b8b568067ed6ae6547cf7",
    },
    {
        "name": "Exp 146 (BGE frozen selector #59281099)",
        "script": ROOT / "scratch" / "build_exp146_v3_frozen_k375.py",
        "output": ROOT / "submissions" / "exp146_v3_bge_frozen_selector_k375.csv",
        "sha256": "116c70f648f39010b31b71b8ae8790edbc1421e62df4cc75010fa3794e04f59f",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_csv_schema(path: Path) -> tuple[int, int, int]:
    import pandas as pd

    df = pd.read_csv(path)
    assert list(df.columns) == ["id", "priority"], f"Unexpected columns: {df.columns}"
    assert len(df) == 596, f"Expected 596 rows, got {len(df)}"
    assert df["id"].nunique() == 596, "Duplicate IDs found"
    n_pos = int((df["priority"] > 0).sum())
    n_zero = int((df["priority"] == 0).sum())
    assert n_pos == 375 and n_zero == 221, f"Expected 375 pos / 221 zero, got {n_pos} / {n_zero}"
    return len(df), n_pos, n_zero


def main() -> int:
    print(f"Python: {sys.version.split()[0]} ({sys.platform})")
    print(f"Repo root: {ROOT}\n")

    all_ok = True
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)

    for target in TARGETS:
        print(f"=== {target['name']} ===")
        script: Path = target["script"]
        out_path: Path = target["output"]
        expected_sha: str = target["sha256"]

        # Preserve original reference CSV in temp dir to avoid mutating tracked files
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            backup = Path(tmp.name)
        had_orig = out_path.exists()
        if had_orig:
            shutil.copy2(out_path, backup)

        try:
            proc = subprocess.run(
                [sys.executable, "-B", str(script)],
                cwd=str(ROOT),
                check=False,
            )
            if proc.returncode != 0:
                print(f"[FAIL] Script exited with code {proc.returncode}")
                all_ok = False
                continue

            if not out_path.exists():
                print(f"[FAIL] Expected output missing: {out_path}")
                all_ok = False
                continue

            n_rows, n_pos, n_zero = verify_csv_schema(out_path)
            actual_sha = sha256_file(out_path)
            copied_out = out_dir / out_path.name
            shutil.copy2(out_path, copied_out)

            # Compare SHA-256 directly; also check LF-normalized SHA-256 for Windows safety
            raw_bytes = out_path.read_bytes()
            lf_sha = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()
            exact_match = actual_sha == expected_sha
            lf_match = lf_sha == expected_sha

            print(f"Schema: {n_rows} rows ({n_pos} positive, {n_zero} zero)")
            print(f"Expected SHA-256: {expected_sha}")
            print(f"Actual   SHA-256: {actual_sha}")
            if exact_match:
                print("[OK] Exact byte-for-byte SHA-256 match!")
            elif lf_match:
                print("[OK] LF-normalized SHA-256 match (CRLF detected on write).")
            else:
                print("[WARN] SHA-256 differs (often due to minor BLAS/floating-point differences across OS/CPU).")
                all_ok = False
            print(f"Copied output to: {copied_out}\n")
        finally:
            if had_orig:
                shutil.move(str(backup), str(out_path))
            elif backup.exists():
                backup.unlink()

    if all_ok:
        print("SUCCESS: All targets reproduced and verified.")
        return 0
    print("DONE with warnings/errors. Check messages above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
