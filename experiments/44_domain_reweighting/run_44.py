#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl"]
# ///
# How to run: python -B experiments/44_domain_reweighting/run_44.py
# Use the existing environment; no installation or network is necessary.
"""Bounded CPU invocations with strict same-run checkpoint continuation."""
from __future__ import annotations

import getopt
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

sys.dont_write_bytecode = True

from c44_contract import HERE, EvidenceError, require
from c44_execute import run
from c44_resume import resume_identity
from c44_store import atomic_json, run_lock
from threadpoolctl import threadpool_limits


def new_output() -> Path:
    output = HERE / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    output.mkdir(exist_ok=False)
    return output


def main() -> None:
    options, positional = getopt.getopt(sys.argv[1:], "", ["resume=", "budget-seconds="])
    require(not positional and len({name for name, _ in options}) == len(options), "Unexpected/duplicate CLI arguments")
    settings = dict(options)
    budget = float(settings.get("--budget-seconds", "1080"))
    require(math.isfinite(budget) and budget > 0, "Budget must be positive finite seconds")
    resume = settings.get("--resume")
    output = Path(resume).resolve() if resume else new_output()
    if resume:
        resume_identity(output)
    print(output, flush=True)
    try:
        with run_lock(output), threadpool_limits(limits=2):
            run(output, budget)
    except (EvidenceError, FileNotFoundError, MemoryError) as error:
        atomic_json(output / f"blocker_{uuid4().hex}.json", {"status": "BLOCKED_NOT_COMPLETE", "reason": str(error)})
        raise


if __name__ == "__main__":
    main()
