"""Run manifests, execution-plan pins and strict same-environment continuation."""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import scipy
import sklearn
from c44_checkpoint import RunIdentity
from c44_contract import HERE, Json, digest, require
from c44_inputs import identity
from c44_store import Archive, atomic_json, ensure_archive


def environment() -> dict[str, str | int]:
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "pandas": version("pandas"),
            "threadpoolctl": version("threadpoolctl"), "platform": platform.platform(), "threads": 2}


def fingerprint(pins: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def create_manifest(output: Path, plan: Archive) -> RunIdentity:
    pins = identity()
    token = uuid4().hex
    ensure_archive(output / "plan.npz", plan)
    protocol = (HERE / "PROTOCOL.md").read_text(encoding="utf-8")
    with (output / "PROTOCOL.md").open("x", encoding="utf-8", newline="") as stream:
        stream.write(protocol)
    manifest: dict[str, Json] = {"format": "resumable_v1", "run_id": token, "identity": pins,
        "environment": environment(), "started_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": digest(output / "plan.npz")}
    (output / "checkpoints").mkdir(exist_ok=False)
    atomic_json(output / "manifest.json", manifest)
    return RunIdentity(token, fingerprint(pins))


def resume_identity(output: Path) -> RunIdentity:
    require(output.resolve().parent == HERE and output.name.startswith("run_"), "Resume path outside experiment 44")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    require(manifest.get("format") == "resumable_v1", "Run is not a current resumable run")
    pins = identity()
    require(manifest["identity"] == pins, "Resume source/input identity mismatch")
    require(manifest["environment"] == environment(), "Resume environment mismatch")
    require(digest(output / "PROTOCOL.md") == digest(HERE / "PROTOCOL.md"), "Resume protocol mismatch")
    require(digest(output / "plan.npz") == manifest["plan_sha256"], "Resume plan hash mismatch")
    token = manifest["run_id"]
    require(type(token) is str and len(token) == 32, "Invalid run token")
    return RunIdentity(token, fingerprint(pins))


def validate_plan(output: Path, plan: Archive) -> None:
    ensure_archive(output / "plan.npz", plan)
