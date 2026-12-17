"""Bounded process-local reuse of eight-edge correction certificates."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING

from flagquantum.qec._surgery.cache import cache_state, eight_disk
from flagquantum.qec._surgery.certification.eight_bound import _certify_eight
from flagquantum.version import __version__

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray

    from flagquantum.qec._surgery._types import _Row
    from flagquantum.qec._surgery.certification.eight_edge import _Eight
    from flagquantum.qec.dem.graph import DecodingGraph


@dataclass(frozen=True)
class _Key:
    epoch: int
    root: Path | None
    generation: bytes
    graph: DecodingGraph
    edges: tuple[tuple[int, int], ...]
    windows: tuple[tuple[int, int, int, int | None], ...]
    totals: bytes
    weight: float
    native: bool = False


@dataclass(frozen=True)
class _Certificate:
    fraction: float
    words: NDArray[np.uint16]
    cdf: NDArray[np.float64]
    # Device keys retain only the identity, never the host certificate.
    token: object = field(default_factory=object)

    def bind(self, eight: _Eight) -> float:
        eight.residual, eight.cdf = self.words, self.cdf
        eight.proof_token = self.token
        return self.fraction

    @property
    def size(self) -> int:
        return self.words.nbytes + self.cdf.nbytes


class _ProofCache:
    """Share projected words and weights, never physical draws or matchers."""

    def __init__(self, limit: int = 2, budget: int = 256 * 1024**2):
        self.limit = limit
        self.budget = budget
        self.lock = Lock()
        self.epoch = 0
        self.entries: OrderedDict[_Key, _Certificate] = OrderedDict()
        self.pending: dict[_Key, Future[_Certificate | None]] = {}
        self.retained = self.evictions = 0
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

    def apply(
        self,
        graph: DecodingGraph,
        edges: list[tuple[int, int]],
        windows: list[_Row],
        eight: _Eight,
    ) -> float:
        # Edge order determines the transitions and the meaning of each
        # stored index. Only grouped odds affect the projected distribution.
        # Each caller resolves parallel mechanisms using its own model.
        root = cache_state.directory()
        token = cache_state.generation(root, __version__)
        cuts = tuple((w["left"], w["stop"], w["right"], w["gap"]) for w in windows)
        with self.lock:
            key = _Key(
                self.epoch,
                root,
                token,
                graph,
                tuple(edges),
                cuts,
                eight.totals.tobytes(),
                eight.weight,
                bool(windows and windows[0].get("backend") == "native"),
            )
            result = self.entries.get(key)
            if result is not None:
                self.hits += 1
                self.entries.move_to_end(key)
                return result.bind(eight)
            future = self.pending.get(key)
            owner = future is None
            if future is None:
                self.misses += 1
                future = self.pending[key] = Future()
            else:
                self.waits += 1
        if not owner:
            result = future.result()
            if result is None:
                return 1.0
            return result.bind(eight)

        try:
            fraction = eight_disk.load_or_build(
                key, eight, lambda: _certify_eight(graph, edges, windows, eight)
            )
            if eight.residual is not None and eight.cdf is not None:
                eight.residual.setflags(write=False)
                eight.cdf.setflags(write=False)
                result = _Certificate(fraction, eight.residual, eight.cdf)
                result.bind(eight)
                with self.lock:
                    if (
                        key.epoch == self.epoch
                        and self.limit
                        and result.size <= self.budget
                    ):
                        while (
                            len(self.entries) >= self.limit
                            or self.retained + result.size > self.budget
                        ):
                            _, old = self.entries.popitem(last=False)
                            self.retained -= old.size
                            self.evictions += 1
                        self.entries[key] = result
                        self.retained += result.size
            future.set_result(result)
            return fraction
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                del self.pending[key]


_proofs = _ProofCache()
