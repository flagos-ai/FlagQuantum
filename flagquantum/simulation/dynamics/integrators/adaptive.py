"""Bounded step doubling for fourth-order Runge-Kutta trajectories."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from ..problem import _error
from ..torch.integrators.runge_kutta import timed_step


@dataclass(frozen=True)
class RK4Interval:
    accepted: int
    rejected: int
    estimated_error: float


@dataclass(frozen=True)
class RK4Report:
    tolerance: float
    intervals: tuple[RK4Interval, ...]

    @property
    def estimated_error(self) -> float:
        return math.fsum(i.estimated_error for i in self.intervals)

    @property
    def accepted(self) -> int:
        return sum(i.accepted for i in self.intervals)

    @property
    def rejected(self) -> int:
        return sum(i.rejected for i in self.intervals)


def adaptive_interval(
    rhs: Callable[[torch.Tensor | None, torch.Tensor], torch.Tensor],
    state: torch.Tensor,
    start: torch.Tensor | None,
    duration: torch.Tensor,
    tolerance: float,
    *,
    error_norm: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, RK4Interval]:
    """Integrate exactly one output interval with a shared mesh for all blocks."""
    # Integer dyadic positions avoid drift and clipping at the right endpoint.
    ticks = 1 << 20
    pos = accepted = rejected = 0
    width = ticks
    errors = []
    for _ in range(4096):
        fraction = width / ticks
        step = duration * fraction
        t = None if start is None else start + duration * (pos / ticks)
        half = step / 2
        mid = None if t is None else t + half
        # Both paths start at (t, state). Keep the shared stage differentiable
        # for the fine solution, including on distributed checkpoint replay.
        first = rhs(t, state)
        with torch.no_grad():
            coarse = timed_step(rhs, t, state, step, initial_derivative=first)
        midpoint = timed_step(rhs, t, state, half, initial_derivative=first)
        fine = timed_step(rhs, mid, midpoint, half)
        del first, midpoint
        # The fine solution's leading local error is the difference / (2^4 - 1).
        delta = fine.detach() - coarse
        error = (
            float(delta.abs().amax() if error_norm is None else error_norm(delta)) / 15
        )
        del delta
        target = tolerance * fraction
        if not math.isfinite(error) or error > target:
            rejected += 1
            if width == 1:
                break
            width //= 2
            del fine, coarse
            continue
        state = fine
        accepted += 1
        errors.append(error)
        pos += width
        if pos == ticks:
            return state, RK4Interval(accepted, rejected, math.fsum(errors))
        # Doubling multiplies the local error per unit time by roughly 16.
        if error < target / 32 and pos % (2 * width) == 0:
            width *= 2
    raise _error(
        "integration_not_converged",
        "adaptive RK4 exhausted its refinement budget; refine the grid or use higher precision",
        "tolerance",
    )
