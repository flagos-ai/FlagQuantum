"""Generation-aware process-local storage with LRU and byte limits."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from concurrent.futures import Future
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

from flagquantum.qec._surgery.cache import cache_state
from flagquantum.version import __version__

if TYPE_CHECKING:
    from pathlib import Path

    from flagquantum.qec._surgery._types import _Row


class _Sized(Protocol):
    @property
    def size(self) -> int: ...


_Value = TypeVar("_Value", bound=_Sized)


@dataclass(frozen=True)
class _Generation:
    epoch: int
    root: Path | None
    token: bytes
    key: Hashable


class _ByteCache(Generic[_Value]):
    """Build each key once per generation without blocking other keys."""

    def __init__(self, limit: int = 8, budget: int = 128 * 1024**2):
        self.limit = limit
        self.budget = budget
        self.lock = Lock()
        self.entries: OrderedDict[_Generation, _Value] = OrderedDict()
        self.pending: dict[_Generation, Future[_Value]] = {}
        self.epoch = self.retained = self.evictions = 0
        self.hits = self.misses = self.waits = 0

    def info(self) -> _Row:
        with self.lock:
            count = self.hits + self.misses
            return dict(
                policy="lru",
                entries=len(self.entries),
                limit=self.limit,
                bytes=self.retained,
                budget=self.budget,
                evictions=self.evictions,
                pending=len(self.pending),
                hits=self.hits,
                misses=self.misses,
                waits=self.waits,
                hit_rate=self.hits / count if count else None,
            )

    def clear(self) -> int:
        with self.lock:
            released = len(self.entries)
            self.entries.clear()
            self.retained = 0
            self.epoch += 1
            return released

    def contains(self, key: Hashable) -> bool:
        """Inspect eligibility without changing LRU order or hit counters."""
        root = cache_state.directory()
        token = cache_state.generation(root, __version__)
        with self.lock:
            return _Generation(self.epoch, root, token, key) in self.entries

    def get(self, key: Hashable, build: Callable[[], _Value]) -> _Value:
        root = cache_state.directory()
        token = cache_state.generation(root, __version__)
        with self.lock:
            slot = _Generation(self.epoch, root, token, key)
            value = self.entries.get(slot)
            if value is not None:
                self.entries.move_to_end(slot)
                self.hits += 1
                return value
            future = self.pending.get(slot)
            owner = future is None
            if future is None:
                self.misses += 1
                future = self.pending[slot] = Future()
            else:
                self.waits += 1
        if not owner:
            return future.result()
        try:
            value = build()
            with self.lock:
                if (
                    slot.epoch == self.epoch
                    and self.limit
                    and value.size <= self.budget
                ):
                    while (
                        len(self.entries) >= self.limit
                        or self.retained + value.size > self.budget
                    ):
                        _, old = self.entries.popitem(last=False)
                        self.retained -= old.size
                        self.evictions += 1
                    self.entries[slot] = value
                    self.retained += value.size
            future.set_result(value)
            return value
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                del self.pending[slot]
