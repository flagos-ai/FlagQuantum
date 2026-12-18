"""Allocate a fixed replay budget using independent pilot observations."""

from __future__ import annotations

import heapq
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from flagquantum.qec._surgery._types import _Row


def _allocate(
    rows: list[_Row],
    remaining: int,
    alpha: float,
    *,
    extend: bool = False,
    tilts: int = 0,
) -> None:
    """Approximately minimize the sum of mass-weighted interval widths.

    Interpolate between the large-n zero-hit upper limit and the normal
    width at the pilot rate. Use the marginal width decrease to assign
    small geometric increments. The reported intervals never use this
    approximation. In staged mode, extend cumulative counts by the
    requested increment. In pilot mode, start fresh inference counts.
    """
    from scipy.special import ndtri

    boundary = -math.log(alpha / 2)
    z = float(-ndtri(alpha / 2))
    if tilts:
        # Match the zero-hit limit and the quadratic log likelihood
        # approximation for interior rates under the tilted tests.
        boundary = math.log(5 / alpha)
        z = math.sqrt(2 * math.log(2 * tilts / (0.6 * alpha)))
    scales = []
    for row in rows:
        hits = row["pilot_failures"]
        count = row["pilot_shots"]
        variance = hits * (count - hits) / count**2
        scales.append(4 * z * z * variance)
        row["shots"] = count + 1 if extend else 1

    def priority(i: int) -> tuple[float, int]:
        n = rows[i]["shots"]
        v = scales[i] * n
        # Negative derivative magnitude of mass * sqrt(a^2 + b*n) / n.
        gain = (boundary**2 + v / 2) / (n * n * math.sqrt(boundary**2 + v))
        return -rows[i]["mass"] * gain, i

    queue = [priority(i) for i in range(len(rows))]
    heapq.heapify(queue)
    if remaining < len(rows):
        raise ValueError("each sampled group needs at least one shot")
    remaining -= len(rows)
    while remaining:
        _, i = queue[0]
        step = min(remaining, max(1, rows[i]["shots"] // 128))
        rows[i]["shots"] += step
        remaining -= step
        heapq.heapreplace(queue, priority(i))


def _plan_allocation(
    budgets: tuple[int, ...],
    exact: list[bool],
    split: bool,
    alpha: float,
    pilot: Callable[[int, int, int], _Row],
) -> list[_Row]:
    """Pool only sampled orders. Keep each directed subgroup separate."""
    orders = [k for k, flag in enumerate(exact) if not flag]
    groups = len(orders) + int(split)
    pool = sum(budgets[k] for k in orders)
    if groups < 2 or pool < 32 * groups:
        return []
    count = min(4096, pool // (32 * groups))
    rows = []
    for k in orders:
        extra = count if split and k == 4 else 0
        trial = pilot(k, count + extra, extra)
        for group in trial.get("subgroups", [trial]):
            if group["exact"]:
                continue
            rows.append(
                dict(
                    order=k,
                    subgroup=group.get("name"),
                    mass=group["mass"],
                    pilot_shots=group["shots"],
                    pilot_failures=group["failures"],
                )
            )
    if len(rows) != groups or sum(r["pilot_shots"] for r in rows) != count * groups:
        raise RuntimeError("inconsistent pilot allocation")
    _allocate(rows, pool - count * groups, alpha)
    return rows
