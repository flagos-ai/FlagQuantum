"""Versioned JSON records with a per-key lock spanning lookup and planning."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Any, TypeVar

_T = TypeVar("_T")


@contextmanager
def _plan_file_lock(path: Path, *, exclusive: bool) -> Iterator[None]:
    """Serialize cache writers while allowing concurrent readers."""

    import fcntl

    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(
            handle.fileno(),
            fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH,
        )
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(data: str) -> str:
    return hashlib.sha256(data.encode()).hexdigest()


class _PlanCache:
    """Cache metadata only. Decode a fresh independent object on every call."""

    def __init__(
        self,
        directory: str | Path | None,
        *,
        split: bool = True,
        owner: str | None = None,
    ):
        self.split = split
        self.owner = owner
        self.directory = Path(directory) if directory is not None else None
        self._memory: dict[str, str] = {}
        self._lock = RLock()

    def _path(self, key: str) -> Path:
        assert self.directory is not None
        parent = self.directory / key[:2] if self.split else self.directory
        return parent / (key + ".json")

    def _read(self, path: Path, key: str) -> str | None:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            content = _json(record["payload"])
            if record["digest"] == _digest(key + content):
                return content
        except (
            FileNotFoundError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            OverflowError,
        ):
            pass
        return None

    def contains(self, identity: object) -> bool:
        key = _digest(_json(identity))
        with self._lock:
            if self.directory is None:
                return key in self._memory
            path = self._path(key)
            if not path.is_file():
                return False
            with _plan_file_lock(path, exclusive=False):
                return self._read(path, key) is not None

    def cleanup(self) -> None:
        """Remove only records from this optimizer, keeping lock inodes stable."""
        with self._lock:
            self._memory.clear()
            if self.directory is None or self.owner is None:
                return
            pattern = "??/*.json" if self.split else "*.json"
            for path in self.directory.glob(pattern):
                if (
                    len(path.stem) != 64
                    or path.is_symlink()
                    or path.parent.is_symlink()
                    or self._path(path.stem) != path
                ):
                    continue
                if any(c not in "0123456789abcdef" for c in path.stem):
                    continue
                with _plan_file_lock(path, exclusive=True):
                    try:
                        record = json.loads(path.read_text(encoding="utf-8"))
                    except (FileNotFoundError, ValueError):
                        continue
                    if (
                        isinstance(record, dict)
                        and record.get("owner") == self.owner
                        and self._read(path, path.stem) is not None
                    ):
                        path.unlink(missing_ok=True)

    def get(
        self,
        identity: object,
        create: Callable[[], dict[str, Any]],
        restore: Callable[[dict[str, Any]], _T],
        *,
        cache_only: bool = False,
        overwrite: bool = False,
        score: Callable[[_T], float] | None = None,
    ) -> tuple[_T, bool]:
        key = _digest(_json(identity))

        def select(encoded: str | None) -> tuple[_T, str | None]:
            current = None
            if encoded is not None and not overwrite:
                current = restore(json.loads(encoded))
                if score is None:
                    return current, None
            if cache_only:
                raise KeyError(key)
            candidate = _json(create())
            result = restore(json.loads(candidate))
            if (
                current is not None
                and score is not None
                and not score(result) < score(current)
            ):
                return current, None
            return result, candidate

        with self._lock:
            if self.directory is None:
                result, encoded = select(self._memory.get(key))
                if encoded is not None:
                    self._memory[key] = encoded
                return result, encoded is None
            path = self._path(key)
            if cache_only and not path.exists():
                raise KeyError(key)
            with _plan_file_lock(path, exclusive=True):
                cached = None if overwrite else self._read(path, key)
                result, encoded = select(cached)
                if encoded is None:
                    return result, True
                payload = json.loads(encoded)
                body = _json(
                    dict(
                        payload=payload,
                        digest=_digest(key + _json(payload)),
                        owner=self.owner,
                    )
                )
                with NamedTemporaryFile(
                    dir=path.parent, delete=False, mode="w", encoding="utf-8"
                ) as handle:
                    temp = Path(handle.name)
                    try:
                        handle.write(body)
                        handle.close()
                        temp.replace(path)
                    finally:
                        temp.unlink(missing_ok=True)
                return result, False
