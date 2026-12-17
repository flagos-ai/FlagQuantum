"""Read-only projections from completed surgery sampling stages."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from flagquantum.qec._surgery.estimation.allocation import _allocate
from flagquantum.qec._surgery.estimation.checkpoint import _decode
from flagquantum.qec._surgery.estimation.sequential import (
    _sequence,
    _stage_size,
    _tilt_grid,
    _tilted_sequence,
)

if TYPE_CHECKING:
    from flagquantum.qec._surgery._types import _Row


def _observations(source: _Row | str | Path) -> _Row:
    if isinstance(source, dict):
        return source
    path = Path(source)
    if path.is_symlink() or not path.is_file():
        raise ValueError("checkpoint requires a regular file")
    state = _decode(path.read_bytes())
    if "forecast" not in state:
        raise ValueError("legacy checkpoint: supply the staged estimator report")
    return {**state["forecast"], **state}


def forecast_surgery_budget(
    source: _Row | str | Path,
    *,
    target_width: float | None = None,
    shots_per_second: float | None = None,
) -> _Row:
    """Estimate additional stochastic draws from a staged report or checkpoint.

    Hold observed group rates fixed, including zeros. This planning estimate
    is not a confidence bound or a guarantee of stopping. Supply measured
    replay throughput to convert draws to seconds. No replay or writes occur.
    """
    if shots_per_second is not None and (
        type(shots_per_second) not in (int, float)
        or not math.isfinite(shots_per_second)
        or shots_per_second <= 0
    ):
        raise ValueError("shots_per_second must be positive and finite")
    try:
        data = _observations(source)
        last = data["stages"][-1]
        target = data["target_width"] if target_width is None else target_width
        method = data["interval_method"]
        confidence = data["confidence"]
        tail = data["tail_mass"]
        extra = data.get("extra_shots", 0)
        budgets = data["shots_by_order"]
        groups = [
            g
            for row in data["strata"]
            for g in row.get("subgroups", [row])
            if not g["exact"]
        ]
        if "initial_pool" in data:
            pool = data["initial_pool"]
        elif "cutoff" in data:
            pool = data["cutoff"]["sampled_budget"] - extra
        else:
            pool = sum(
                n
                for n, row in zip(budgets, data["strata"], strict=True)
                if not row["exact"]
            )
        counts = [g["shots"] for g in groups]
        hits = [g["failures"] for g in groups]
        masses = [g["mass"] for g in groups]
        current = last["width"]
        if (
            method not in ("tilted_odds_cs", "multiscale_odds_cs", "beta_mixture_cs")
            or not 0 < confidence < 1
            or not 0 <= tail <= current
            or counts != last["shots"]
            or hits != last["failures"]
            or any(
                type(n) is not int or type(h) is not int or n <= 0 or not 0 <= h <= n
                for n, h in zip(counts, hits, strict=True)
            )
            or any(not 0 <= m <= 1 for m in masses)
            or type(extra) is not int
            or extra < 0
            or type(pool) is not int
            or pool < len(groups)
            or any(type(n) is not int or n < 0 for n in budgets)
            or not pool <= sum(budgets) <= 2**53 - 1 - extra
            or sum(counts) > pool + extra
        ):
            raise ValueError("inconsistent staged observations")
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("expected a staged estimator report or checkpoint") from exc
    if type(target) not in (int, float) or not 0 < target <= 1:
        raise ValueError("target_width must be in (0, 1]")

    k = len(groups)
    alpha = (1 - confidence) / max(1, k)
    multiscale = method == "multiscale_odds_cs"
    grid = _tilt_grid(pool) if k and method != "beta_mixture_cs" else ()
    used = sum(counts)
    unused = pool + extra - used
    limit = 2**53 - 1 - sum(budgets) - extra + unused
    rates = [h / n for h, n in zip(hits, counts, strict=True)]
    # At fixed interior rates the narrowest tilt still leaves a gap
    # as the likelihood cost tends to zero. Endpoint bets close that gap.
    floor = tail
    if grid and not multiscale:
        t = grid[-1]
        floor += math.fsum(
            m
            * (math.expm1(-t * p) / math.expm1(-t) - math.expm1(t * p) / math.expm1(t))
            for m, p in zip(masses, rates, strict=True)
            if 0 < p < 1
        )

    def result(
        status: str, draws: int | None = None, width: float | None = None
    ) -> _Row:
        return dict(
            status=status,
            target_width=target,
            current_width=current,
            projected_floor=floor,
            sampled_shots=used,
            remaining_budget=unused,
            zero_failure_groups=rates.count(0),
            additional_shots=draws,
            projected_width=width,
            additional_seconds=(
                draws / shots_per_second
                if draws is not None and shots_per_second
                else None
            ),
        )

    if current <= target:
        return result("target_met", 0, current)
    if target <= tail or not k:
        return result("tail_floor")
    if target <= floor:
        return result("projected_grid_floor")

    def project(size: int) -> tuple[list[int], float]:
        plans = [
            dict(mass=m, pilot_shots=n, pilot_failures=h)
            for m, n, h in zip(masses, counts, hits, strict=True)
        ]
        _allocate(plans, size, alpha, extend=True, tilts=len(grid))
        proposed = [plan["shots"] for plan in plans]
        widths = [tail]
        for n, p, m in zip(proposed, rates, masses, strict=True):
            h = round(n * p)
            lo, hi = (
                _tilted_sequence(h, n, alpha, grid, multiscale=multiscale)
                if grid
                else _sequence(h, n, alpha)
            )
            widths.append(m * (hi - lo))
        return proposed, math.fsum(widths)

    draws = 0
    while limit - draws >= k:
        remaining = unused - draws if draws < unused else limit - draws
        if remaining < k:
            return result("budget_limit")
        size = _stage_size(used + draws, remaining, k)
        proposed, width = project(size)
        if width <= target:
            # Refine the crossing within this look. Integer hits can make
            # the width nonmonotone, so retain a tested passing endpoint.
            low = k - 1
            while size - low > 1:
                mid = (low + size) // 2
                _, candidate = project(mid)
                if candidate <= target:
                    size, width = mid, candidate
                else:
                    low = mid
            return result("projected", draws + size, width)
        draws += size
        counts = proposed
        hits = [round(n * p) for n, p in zip(counts, rates, strict=True)]
    return result("budget_limit")
