"""Bounded CPU prefetch for directed fault mechanisms."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
from numpy.typing import NDArray

_STREAM = "directed-batch-v1"
_Ids = NDArray[np.int64]


def _draw_batches(
    draw: Callable[[int, np.random.Generator], _Ids],
    shots: int,
    batch: int,
    seed: int,
    key: tuple[int, ...],
    workers: int,
    pool: ThreadPoolExecutor | None,
) -> Iterator[_Ids]:
    """Keep legacy draws intact or assign one independent stream per batch."""
    starts = range(0, shots, batch)
    if not workers:
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))
        for start in starts:
            yield draw(min(shots - start, batch), rng)
        return

    def sample(start: int) -> _Ids:
        # Rejection consumes variable numbers of draws. Never share a generator
        # across batches or use scheduling information to determine its state.
        path = (0, 1, len(key), *key, start // batch)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=path))
        return draw(min(shots - start, batch), rng)

    if pool is None:
        for start in starts:
            yield sample(start)
        return

    pending: deque[Future[_Ids]] = deque()
    try:
        for start in starts:
            pending.append(pool.submit(sample, start))
            if len(pending) == 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()
