"""Test with only the two pre-existing output files. No rank10 reference in the sandbox."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from subprocess import run
import sys
from tempfile import TemporaryDirectory

import reproduce_rank10 as r


def test(outputs):
    ids, p = r.inputs(outputs)
    baseline = r.rebuild_base(ids, p)
    original_bytes = ("id,priority\r\n" + "".join(
        f"{i},{float(x)}\r\n" for i, x in zip(ids, baseline, strict=True))).encode()
    r.require(sha256(original_bytes).hexdigest() ==
              "c54a9823931ec02e82a81ba2bdddb22af077265847c1480cd8ebe0862c78c311",
              "Original Exp138 priorities are different")
    _, moved = r.rerank(ids, baseline)
    r.require(moved == 325, "Unexpected number of changed ranks")
    with TemporaryDirectory() as d:
        root = Path(d)
        for name in ("reproduce_rank10.py", "tail_signals.npz", "retrieval_scores.npz"):
            copyfile(r.HERE / name, root / name)
        out = root / "output"
        out.mkdir()
        for key in ("136", "146"):
            copyfile(outputs / r.NAMES[key], out / r.NAMES[key])
            r.audited(out / r.NAMES[key], key)
        cmd = [sys.executable, "-B", "reproduce_rank10.py"]
        run(cmd, cwd=root, check=True)
        for key in ("136", "146", "rank10"):
            r.audited(out / r.NAMES[key], key)
        correct = r.audited(r.HERE / "reference" / r.NAMES["rank10"], "rank10")
        r.require((out / r.NAMES["rank10"]).read_bytes() == correct, "CSV mismatch")
        # Negative control: corrupt only the temporary copy and check refusal.
        (out / r.NAMES["136"]).write_bytes(b"invalid\n")
        failure = run(cmd, cwd=root, capture_output=True)
        r.require(failure.returncode != 0 and b"SHA-256 mismatch" in failure.stderr,
                  "Corrupt Exp136 should be refused")
        r.audited(out / r.NAMES["rank10"], "rank10")
    print("PASS: 3/3 hashes, original Exp138 base, 325 moved, clean generation, corrupt input refused.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("output"))
    test(cli.parse_args().output)
