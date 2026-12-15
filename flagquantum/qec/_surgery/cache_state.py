"""Process counters and per-release disk generations for surgery compilation."""

from __future__ import annotations

import hashlib
import os
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from secrets import token_bytes
from tempfile import NamedTemporaryFile
from threading import Lock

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
    return dict(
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
