"""Time-uniform inference and staged allocation for surgery fault strata."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from flagquantum.qec._surgery.allocation import _allocate

if TYPE_CHECKING:
    from collections.abc import Callable

    from flagquantum.qec._surgery.vm import _Row


def _sequence(hits: int, n: int, alpha: float) -> tuple[float, float]:
    """Invert a Bernoulli likelihood ratio mixed over Beta(0.1, 0.1).

    For the true rate the mixture is a nonnegative martingale (a
    supermartingale at the endpoints). Ville's inequality bounds the
    probability of ever crossing 1/alpha. Return the outer bisection
    endpoints, allowing slack for roundoff in log likelihoods.
    """
    from scipy.special import betaln

    misses = n - hits
    prior = 0.1
    threshold = float(
        betaln(hits + prior, misses + prior) - betaln(prior, prior)
    ) + math.log(alpha)
    threshold -= 64 * math.ulp(1.0) * n * math.log1p(n)
    mean = hits / n

    def bound(outside: float) -> float:
        inside = mean
        for _ in range(100):
            mid = (inside + outside) / 2
            if mid == inside or mid == outside:
                break
            if hits * math.log(mid) + misses * math.log1p(-mid) < threshold:
                outside = mid
            else:
                inside = mid
        return outside

    return bound(0.0) if hits else 0.0, bound(1.0) if misses else 1.0


def _update(row: _Row, alpha: float) -> None:
    """Replace a temporary stage interval with cumulative anytime bounds."""
    if row["exact"]:
        return
    if "subgroups" in row:
        groups = row["subgroups"]
        for group in groups:
            _update(group, alpha)
        for key in ("conditional_rate", "conditional_lower", "conditional_upper"):
            row[key] = math.fsum(g["share"] * g[key] for g in groups)
    else:
        hits, n = row["failures"], row["shots"]
        row["conditional_rate"] = hits / n
        row["conditional_lower"], row["conditional_upper"] = _sequence(hits, n, alpha)
    row["contribution"] = row["mass"] * row["conditional_rate"]
    row["lower"] = row["mass"] * row["conditional_lower"]
    row["upper"] = row["mass"] * row["conditional_upper"]


def _merge(row: _Row, delta: _Row) -> None:
    for key in ("shots", "failures"):
        row[key] += delta[key]
    for group, other in zip(
        row.get("subgroups", []), delta.get("subgroups", []), strict=True
    ):
        _merge(group, other)


def _stages(
    strata: list[_Row],
    pool: int,
    tail: float,
    alpha: float,
    target: float,
    replay: Callable[[int, int, int, int], _Row],
) -> _Row:
    """Adapt after each look using only previous observations.

    The first stage is already recorded in strata. Keep one local clock
    for each stochastic group, independent of the order of replay.
    """
    groups = [
        (row["order"], group)
        for row in strata
        for group in row.get("subgroups", [row])
        if not group["exact"]
    ]
    history = []
    while True:
        for row in strata:
            _update(row, alpha)
        # Avoid subtracting two nearly equal totals near probability one.
        width = math.fsum(
            [
                tail,
                *(
                    g["mass"] * (g["conditional_upper"] - g["conditional_lower"])
                    for _, g in groups
                ),
            ]
        )
        history.append(
            dict(
                total_shots=sum(row["shots"] for row in strata),
                shots=[g["shots"] for _, g in groups],
                failures=[g["failures"] for _, g in groups],
                lower=min(1.0, math.fsum(row["lower"] for row in strata)),
                upper=min(1.0, math.fsum([tail, *(row["upper"] for row in strata)])),
                width=width,
            )
        )
        used = sum(history[-1]["shots"])
        remaining = pool - used
        if width <= target or not remaining:
            break
        size = min(remaining, max(len(groups), used // 2))
        if remaining - size < len(groups):
            size = remaining
        # Reserve one new draw per group. Compare marginal gains at
        # cumulative sample counts, not just within the next increment.
        plans = [
            dict(mass=g["mass"], pilot_shots=g["shots"], pilot_failures=g["failures"])
            for _, g in groups
        ]
        _allocate(plans, size, alpha, extend=True)
        counts: dict[int, int] = {}
        extra = 0
        for (k, g), plan in zip(groups, plans, strict=True):
            count = plan["shots"] - g["shots"]
            counts[k] = counts.get(k, 0) + count
            if g.get("name") == "length_eight":
                extra = count
        for k, count in counts.items():
            _merge(strata[k], replay(k, count, extra, len(history) + 1))
    return dict(
        target_width=target,
        target_met=width <= target,
        stop_reason="target_width" if width <= target else "budget_exhausted",
        interval_method="beta_mixture_cs",
        stages=history,
        adaptive=bool(groups),
        pilot_shots=0,
        allocation=[
            dict(
                order=k,
                subgroup=g.get("name"),
                mass=g["mass"],
                shots=g["shots"],
                pilot_shots=0,
                pilot_failures=0,
            )
            for k, g in groups
        ],
    )
