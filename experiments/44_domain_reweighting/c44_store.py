"""Exclusive atomic artifact publication; unpublished partial files are never inputs."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import assert_never
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
from c44_contract import EvidenceError, Json, require


@dataclass(frozen=True, slots=True)
class Archive:
    arrays: dict[str, np.ndarray]


class LockPlatform(StrEnum):
    WINDOWS = "nt"
    POSIX = "posix"


def array_digest(archive: Archive) -> str:
    value = hashlib.sha256()
    for name, array in sorted(archive.arrays.items()):
        require(not array.dtype.hasobject, "Object arrays cannot be checkpointed without pickle")
        header = json.dumps([name, array.dtype.str, list(array.shape)], separators=(",", ":"))
        value.update(len(header.encode()).to_bytes(8, "big"))
        value.update(header.encode())
        value.update(np.ascontiguousarray(array).tobytes())
    return value.hexdigest()


def atomic_json(path: Path, value: Json) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.partial")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def atomic_archive(path: Path, archive: Archive) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.partial")
    require("payload_sha256" not in archive.arrays, "Reserved archive checksum field")
    with temporary.open("x+b") as stream:
        np.savez_compressed(stream, **archive.arrays, payload_sha256=np.asarray(array_digest(archive)))
        stream.flush()
        stream.seek(0)
        checksum = hashlib.file_digest(stream, "sha256").hexdigest().encode("ascii")
        stream.seek(0, os.SEEK_END)
        stream.write(b"\nC44_SHA256:" + checksum)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def read_archive(path: Path) -> Archive:
    try:
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            require(size >= 76, f"Truncated checkpoint: {path.name}")
            stream.seek(-76, os.SEEK_END)
            footer = stream.read()
            require(footer.startswith(b"\nC44_SHA256:"), f"Checkpoint seal missing: {path.name}")
            stream.seek(0)
            value = hashlib.sha256()
            remaining = size - 76
            while remaining:
                block = stream.read(min(1024*1024, remaining))
                require(bool(block), "Truncated checkpoint during read")
                value.update(block)
                remaining -= len(block)
            require(value.hexdigest().encode("ascii") == footer[12:], f"Checkpoint file checksum mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as saved:
            checksum = str(saved["payload_sha256"].item())
            archive = Archive({name: saved[name] for name in saved.files if name != "payload_sha256"})
        require(array_digest(archive) == checksum, f"Checkpoint payload checksum mismatch: {path.name}")
        return archive
    except (OSError, EOFError, ValueError, KeyError, BadZipFile) as error:
        raise EvidenceError(f"Corrupt archive {path.name}: {error}") from error


def ensure_json(path: Path, value: Json) -> None:
    if path.exists():
        require(json.loads(path.read_text(encoding="utf-8")) == value, f"Existing artifact mismatch: {path.name}")
    else:
        atomic_json(path, value)


def ensure_archive(path: Path, archive: Archive) -> None:
    if path.exists():
        require(array_digest(read_archive(path)) == array_digest(archive), f"Existing artifact mismatch: {path.name}")
    else:
        atomic_archive(path, archive)


@contextmanager
def run_lock(output: Path) -> Iterator[None]:
    """OS locks release on process death; a persistent lock file is not a completion marker."""
    try:
        platform = LockPlatform(os.name)
    except ValueError as error:
        raise EvidenceError(f"Unsupported lock platform: {os.name}") from error
    with (output / "run.lock").open("a+b") as stream:
        if os.fstat(stream.fileno()).st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        match platform:
            case LockPlatform.WINDOWS:
                import msvcrt
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as error:
                    raise EvidenceError("Run already locked by another process") from error
                try:
                    yield
                finally:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            case LockPlatform.POSIX:
                import fcntl
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as error:
                    raise EvidenceError("Run already locked by another process") from error
                try:
                    yield
                finally:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            case unreachable:
                assert_never(unreachable)
