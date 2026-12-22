"""Equal-count crossover timing for independently qualified MPS drivers.

Order balance applies within each measured row. Keep the first sample
after a worker handoff, even when later samples in the same burst are faster.
The all-sample median is the primary timing. Position summaries diagnose
sensitivity to burst length. Accuracy and device checks are separate.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Any

from benchmarks.mps_forward_repeats import KEYS, LIMIT, _require

BURSTS = (2, 8, 8, 2, 8, 2, 2, 8)


def orders(drivers: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Return a Williams design preceded by one explicit warmup row."""
    arms = KEYS + drivers
    n = len(arms)
    _require(
        bool(drivers) and len(set(arms)) == n and all(arms), "Invalid comparison arms"
    )
    offsets = [0] + [(i + 1) // 2 if i % 2 else -(i // 2) for i in range(1, n)]
    rows = [tuple(arms[(i + j) % n] for j in offsets) for i in range(n)]
    if n % 2:
        rows += [row[::-1] for row in rows]
    return [arms, *rows]


def timing(
    block: int, drivers: tuple[str, ...], rows: list[tuple[int, str, list[float]]]
) -> dict[str, Any]:
    """Audit a full block in capture order, including its warmup calls."""
    _require(type(block) is int and 0 <= block < len(BURSTS), "Invalid block")
    n = BURSTS[block]
    layout = orders(drivers)
    expected = [(i, k) for i, order in enumerate(layout) for k in order]
    _require([(i, k) for i, k, _ in rows] == expected, "Unexpected timing order")
    groups: dict[str, list[list[float]]] = {k: [] for k in layout[0]}
    for i, k, samples in rows:
        _require(
            type(i) is int
            and len(samples) == n
            and all(type(t) in (int, float) and 0 < t < math.inf for t in samples),
            "Invalid samples",
        )
        if i:
            groups[k].append(samples)

    def measure(start: int, end: int) -> dict[str, Any]:
        times = {
            k: median(t for burst in group for t in burst[start:end])
            for k, group in groups.items()
        }
        fastest = min(drivers, key=times.__getitem__)
        return dict(
            ms=times,
            winner=fastest,
            speedup=times[fastest] / times["auto"],
            ratio=times["auto"] / times["old"],
        )

    total = measure(0, n)
    return dict(
        block=block,
        burst=n,
        samples_per_arm=n * (len(layout) - 1),
        all_samples=total,
        first=measure(0, 1),
        remaining=measure(1, n),
        within_limit=total["ratio"] <= LIMIT,
    )
