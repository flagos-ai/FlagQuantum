"""Time-uniform inference and staged allocation for surgery fault strata."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

from flagquantum.qec._surgery.estimation.allocation import _allocate

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from flagquantum.qec._surgery._types import _Row
    from flagquantum.qec._surgery.estimation.checkpoint import _Checkpoint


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


def _tilt_grid(pool: int) -> tuple[float, ...]:
    """Fix the odds multipliers in log space before observing any draws."""
    grid = [8.0]
    while grid[-1] > 4 / math.sqrt(pool):
        grid.append(grid[-1] / 1.6)
    return tuple(grid)


def _interval_method(tilted: bool | Literal["multiscale"]) -> str:
    if tilted == "multiscale":
        return "multiscale_odds_cs"
    return "tilted_odds_cs" if tilted else "beta_mixture_cs"


def _tilt_costs(
    grid: tuple[float, ...], n: int, alpha: float, multiscale: bool
) -> Iterator[tuple[float, float]]:
    """Yield log-test thresholds per draw with preassigned error shares."""
    base = 0.48 if multiscale else 0.6
    cost = math.log(2 * len(grid) / (base * alpha)) / n
    for t in grid:
        yield t, cost
    if multiscale:
        # Both signs share 12% across all finer scales. The weights
        # 1/j - 1/(j+1) sum to one, independently of future extensions.
        t = grid[-1]
        j = 0
        while t > 4 / math.sqrt(n):
            t /= 1.6
            j += 1
            yield t, math.log(2 * j * (j + 1) / (0.12 * alpha)) / n


def _tilted_sequence(
    hits: int,
    n: int,
    alpha: float,
    grid: tuple[float, ...],
    *,
    multiscale: bool = False,
) -> tuple[float, float]:
    """Invert fixed odds-ratio tests, including all-hit and all-miss bets.

    For candidate p and signed tilt t, the log likelihood ratio is
    t * hits - n * log1p(p * expm1(t)). Each fixed alternative gets
    its own error allowance, so intersecting the intervals is valid at
    all sample counts. Infinite tilts spend 20% per side.
    """
    rate = hits / n
    boundary = math.log(5 / alpha) / n
    lo = math.exp(-boundary) if hits == n else 0.0
    hi = -math.expm1(-boundary) if not hits else 1.0
    for t, cost in _tilt_costs(grid, n, alpha, multiscale):
        lo = max(lo, math.expm1(t * rate - cost) / math.expm1(t))
        hi = min(hi, math.expm1(-t * rate - cost) / math.expm1(-t))
    # Allow for rounding the empirical rate, exponentials and division.
    # The lower numerator can nearly cancel, so scale its allowance
    # by the empirical rate rather than by the resulting tiny endpoint.
    slack = 64 * math.ulp(1.0)
    return max(0.0, lo - rate * slack), min(1.0, hi * (1 + slack))


def _update(row: _Row, alpha: float, grid: tuple[float, ...], multiscale: bool) -> None:
    """Replace a temporary stage interval with cumulative anytime bounds."""
    if row["exact"]:
        return
    if "subgroups" in row:
        groups = row["subgroups"]
        for group in groups:
            _update(group, alpha, grid, multiscale)
        for key in ("conditional_rate", "conditional_lower", "conditional_upper"):
            row[key] = math.fsum(g["share"] * g[key] for g in groups)
    else:
        hits, n = row["failures"], row["shots"]
        row["conditional_rate"] = hits / n
        row["conditional_lower"], row["conditional_upper"] = (
            _tilted_sequence(hits, n, alpha, grid, multiscale=multiscale)
            if grid
            else _sequence(hits, n, alpha)
        )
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


def _stage_size(used: int, remaining: int, groups: int) -> int:
    """Grow by half, absorbing any remainder too small for a full look."""
    size = min(remaining, max(groups, used // 2))
    return remaining if remaining - size < groups else size


def _stages(
    strata: list[_Row],
    pool: int,
    tail: float,
    alpha: float,
    target: float,
    replay: Callable[[int, int, int, int], _Row],
    *,
    tilted: bool | Literal["multiscale"] = False,
    checkpoint: _Checkpoint | None = None,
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
    grid = _tilt_grid(pool) if tilted and groups else ()
    # Keep the original tilt grid fixed even when the cap grows. Rebuild
    # the last look from saved counts without consuming a replay stream.
    restored = checkpoint.history if checkpoint is not None else []
    history = restored[:-1]
    if checkpoint is not None:
        pool += checkpoint.extra
    while True:
        for row in strata:
            _update(row, alpha, grid, tilted == "multiscale")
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
        if checkpoint is not None and len(history) > len(restored):
            checkpoint.save(strata, history)
        used = sum(history[-1]["shots"])
        remaining = pool - used
        if width <= target or not remaining:
            break
        size = _stage_size(used, remaining, len(groups))
        # Reserve one new draw per group. Compare marginal gains at
        # cumulative sample counts, not just within the next increment.
        plans = [
            dict(mass=g["mass"], pilot_shots=g["shots"], pilot_failures=g["failures"])
            for _, g in groups
        ]
        _allocate(plans, size, alpha, extend=True, tilts=len(grid))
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
        interval_method=_interval_method(tilted),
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
