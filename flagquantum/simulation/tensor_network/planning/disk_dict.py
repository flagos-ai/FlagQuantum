"""Memory-backed or persistent mapping for trusted, picklable values.

Derived from ``cotengra/utils.py`` in cotengra 0.8.3, Copyright
(c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: SQLite transactions, structured keys, isolated cleanup.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import json
import pickle
import sqlite3
from collections.abc import Iterator, MutableMapping
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

_Key = str | tuple[str, ...]


class DiskDict(MutableMapping[_Key, Any]):
    """A mapping with a process-local read cache and optional disk persistence.

    Supply a private, trusted directory only. Values are unpickled on read.
    The native plan cache uses separate JSON records and never reads this file.
    """

    def __init__(
        self,
        directory: str | Path | None = None,
        max_retries: int = 3,
        retry_delay: float = 0.01,
    ) -> None:
        self._mem_cache: dict[_Key, Any] = {}
        self._directory = Path(directory) if directory is not None else None
        self.max_retries = int(max_retries)
        self.retry_delay = float(retry_delay)
        if self.max_retries < 1 or self.retry_delay < 0:
            raise ValueError("Expected positive retries and a non-negative delay")
        self._file: Path | None = None
        if self._directory is not None:
            self._directory.mkdir(parents=True, exist_ok=True)
            self._file = self._directory / ".fq-diskdict-v1.sqlite3"
            with self._transaction() as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, value BLOB NOT NULL)"
                )

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        if self._file is None or self._file.is_symlink():
            raise ValueError("Expected a private disk cache file")
        with (
            closing(
                sqlite3.connect(self._file, timeout=self.max_retries * self.retry_delay)
            ) as db,
            db,
        ):
            yield db

    @staticmethod
    def _encode(key: _Key) -> str:
        if isinstance(key, str) or (
            isinstance(key, tuple) and all(isinstance(k, str) for k in key)
        ):
            return json.dumps(key)
        raise TypeError("Disk keys must be strings or tuples of strings")

    def __getitem__(self, key: _Key) -> Any:
        if key in self._mem_cache:
            return self._mem_cache[key]
        if self._file is None:
            raise KeyError(key)
        with self._transaction() as db:
            row = db.execute(
                "SELECT value FROM entries WHERE key=?", (self._encode(key),)
            ).fetchone()
        if row is None:
            raise KeyError(key)
        value = pickle.loads(row[0])
        self._mem_cache[key] = value
        return value

    def __contains__(self, key: object) -> bool:
        if key in self._mem_cache:
            return True
        if self._file is None or not isinstance(key, (str, tuple)):
            return False
        with self._transaction() as db:
            return (
                db.execute(
                    "SELECT 1 FROM entries WHERE key=?", (self._encode(key),)
                ).fetchone()
                is not None
            )

    def __setitem__(self, key: _Key, value: Any) -> None:
        if self._file is not None:
            data = pickle.dumps(value)
            with self._transaction() as db:
                db.execute(
                    "INSERT OR REPLACE INTO entries VALUES (?,?)",
                    (self._encode(key), data),
                )
        self._mem_cache[key] = value

    def __delitem__(self, key: _Key) -> None:
        if self._file is not None:
            with self._transaction() as db:
                rows = db.execute(
                    "DELETE FROM entries WHERE key=?", (self._encode(key),)
                ).rowcount
            if rows:
                self._mem_cache.pop(key, None)
                return
        del self._mem_cache[key]

    def __iter__(self) -> Iterator[_Key]:
        if self._file is None:
            yield from self._mem_cache
            return
        with self._transaction() as db:
            keys = db.execute("SELECT key FROM entries ORDER BY rowid").fetchall()
        for (encoded,) in keys:
            key = json.loads(encoded)
            yield key if isinstance(key, str) else tuple(key)

    def __len__(self) -> int:
        if self._file is None:
            return len(self._mem_cache)
        with self._transaction() as db:
            return int(db.execute("SELECT COUNT(*) FROM entries").fetchone()[0])

    def clear(self) -> None:
        if self._file is not None:
            with self._transaction() as db:
                db.execute("DELETE FROM entries")
        self._mem_cache.clear()

    def cleanup(self, delete_dir: bool = False) -> None:
        """Clear owned records and optionally remove the empty directory."""
        self.clear()
        if delete_dir and self._file is not None and self._directory is not None:
            self._file.unlink()
            if not any(self._directory.iterdir()):
                self._directory.rmdir()
            self._file = None
