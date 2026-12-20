"""Annealing temperature schedules.

Derived from ``cotengra/pathfinders/path_simulated_annealing.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator


def linspace_generator(
    start: float, stop: float, num: int, log: bool = False
) -> Iterator[float]:
    """Generate a sequence of ``num`` evenly spaced floats between ``start``
    and ``stop``.

    Parameters
    ----------
    start : float
        The starting value.
    stop : float
        The stopping value.
    num : int
        The number of values to generate.
    log : bool, optional
        Whether to generate the sequence in log space.

    Yields
    ------
    float
    """
    if not log:
        if num == 1:
            yield (start + stop) / 2
        else:
            step = (stop - start) / (num - 1)
            for i in range(num):
                yield start + i * step

    else:
        log_start = math.log2(start)
        log_stop = math.log2(stop)

        if num == 1:
            yield 2 ** ((log_start + log_stop) / 2)
        else:
            step = (log_stop - log_start) / (num - 1)
            for i in range(num):
                yield 2 ** (log_start + i * step)
