"""Universal cross-platform reproduction script (Windows & macOS).

Runs Exp 136 and Exp 146, then builds Exp138 SPECTER2 rank10 and verifies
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


def verify_generated(path: Path, expected_sha: str, stage: Path) -> None:
    rows, positive, zero = verify_csv_schema(path)
    raw = path.read_bytes()
    # The archived submissions are CRLF. Only normalize line breaks, never the numbers.
    canonical = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(canonical).hexdigest() != expected_sha:
        raise ValueError(f"Not an EOL-only difference: {path.name}; raw={sha256_file(path)}")
    (stage / path.name).write_bytes(canonical)
    print(f"[OK] {path.name} {rows} rows, {positive} positive, {zero} zero; "
          f"line_endings_adjusted={raw != canonical}; sha256={expected_sha}")


def main() -> int:
    print(f"Python: {sys.version.split()[0]} ({sys.platform})")
    print(f"Repo root: {ROOT}\n")
    # Each output must be newly generated in this run. Stale files cannot pass.
    with tempfile.TemporaryDirectory(prefix="repro-") as work:
        stage = Path(work)
        for target in TARGETS:
            print(f"=== {target['name']} ===", flush=True)
            path = target["output"]
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                backup = Path(tmp) / path.name
                if path.exists():
                    path.replace(backup)
                try:
                    subprocess.run([sys.executable, "-B", str(target["script"])],
                                   cwd=ROOT, check=True)
                    if not path.is_file():
                        raise FileNotFoundError(f"No fresh output: {path}")
                    verify_generated(path, target["sha256"], stage)
                finally:
                    if backup.exists():
                        backup.replace(path)
                    elif path.is_file():
                        path.unlink()
        finish(stage, ROOT / "output")
    return 0


def finish(stage: Path, out_dir: Path) -> None:
    from rank10.reproduce_rank10 import generate
    third = generate(stage, verify_three=True)
    verify_csv_schema(third)
    out_dir.mkdir(exist_ok=True)
    for file in stage.glob("*.csv"):
        shutil.copyfile(file, out_dir / file.name)
    print(f"SUCCESS: All three exact files verified and copied to {out_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
