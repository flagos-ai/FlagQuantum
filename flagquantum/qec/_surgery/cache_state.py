"""Process counters and per-release disk generations for surgery compilation."""

from __future__ import annotations

import hashlib
import os
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from secrets import token_bytes
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic, sleep
from typing import TypeVar

_T = TypeVar("_T")
_lock = Lock()
_counts: Counter[tuple[str, str]] = Counter()


def record(layer: str, outcome: str) -> None:
    with _lock:
        _counts[layer, outcome] += 1


def stats(layer: str) -> dict[str, int | float | None]:
    with _lock:
        hits = _counts[layer, "hits"]
        misses = _counts[layer, "misses"]
        waits = _counts[layer, "waits"]
        diagnostics = (
            {}
            if layer == "memory"
            else {
                name: _counts[layer, name]
                for name in (
                    "coalesced",
                    "timeouts",
                    "lock_errors",
                    "write_errors",
                    "invalid_records",
                    "collisions",
                    "read_errors",
                )
            }
        )
    return dict(
        **diagnostics,
        hits=hits,
        misses=misses,
        waits=waits,
        hit_rate=hits / (hits + misses) if hits + misses else None,
    )


def directory() -> Path | None:
    value = os.environ.get("FQ_SURGERY_CACHE_DIR")
    return Path(value).absolute() if value else None


def _marker(root: Path, version: str) -> Path:
    return root / (".fq-generation-" + hashlib.sha256(version.encode()).hexdigest())


def generation(root: Path | None, version: str, *, strict: bool = False) -> bytes:
    if root is None:
        return b""
    try:
        with _marker(root, version).open("rb") as stream:
            token = stream.read(33)
        if len(token) == 32:
            return token
    except FileNotFoundError:
        return b""
    except OSError:
        if strict:
            raise
    if strict:
        raise OSError("invalid surgery cache generation marker")
    # Unreadable or damaged markers must never revive the initial generation.
    return token_bytes(32)


def rotate(root: Path, version: str) -> None:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=root, delete=False)
    path = Path(stream.name)
    try:
        with stream:
            stream.write(token_bytes(32))
        path.replace(_marker(root, version))
    finally:
        path.unlink(missing_ok=True)


def tag(version: str, token: bytes) -> bytes:
    return hashlib.sha256(version.encode()).digest() + hashlib.sha256(token).digest()


@contextmanager
def publication_lock(folder: Path) -> Iterator[None]:
    """Serialize publication and pruning on the same directory inode."""
    if os.name != "posix":
        # These systems support atomic replacement but not directory flock.
        yield
        return
    import fcntl

    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def wait_seconds() -> float:
    """Bound each slot wait even for malformed environment values."""
    try:
        seconds = float(os.environ.get("FQ_SURGERY_CACHE_WAIT_SECONDS", "30"))
    except ValueError:
        return 30.0
    return seconds if 0 <= seconds <= 3600 else 30.0


@contextmanager
def _claim(layer: str, path: Path) -> Iterator[bool]:
    """Hold a stable, bounded slot lock through compilation and publication."""
    if os.name != "posix":
        yield True
        return
    import fcntl

    folder = path.parent.parent / ".surgery-locks"
    fd = None
    publish = False
    try:
        try:
            folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            folder.mkdir(mode=0o700, exist_ok=True)
            if folder.is_symlink():
                raise OSError("symlinked surgery lock directory")
            fd = os.open(
                folder / (path.name + ".lock"),
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
            )
            deadline = monotonic() + wait_seconds()
            delay = 0.002
            waiting = False
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    publish = True
                    break
                except BlockingIOError:
                    if not waiting:
                        record(layer, "waits")
                        waiting = True
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        record(layer, "timeouts")
                        break
                    sleep(min(delay, remaining))
                    delay = min(0.05, delay * 2)
        except OSError:
            record(layer, "lock_errors")
        yield publish
    finally:
        if fd is not None:
            os.close(fd)


@contextmanager
def lookup(
    layer: str, path: Path, read: Callable[[], _T | None]
) -> Iterator[tuple[_T | None, bool]]:
    """Count a logical lookup once, including a second read after contention."""
    value = read()
    if value is not None:
        record(layer, "hits")
        yield value, False
        return
    with _claim(layer, path) as publish:
        # A writer may have finished between the optimistic read and flock.
        value = read()
        if value is not None:
            record(layer, "coalesced")
            record(layer, "hits")
        else:
            record(layer, "misses")
        yield value, publish and value is None
