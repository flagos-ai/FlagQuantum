from __future__ import annotations

from collections.abc import Callable

import torch


def _runge_kutta_4_step(
    derivative: Callable[[torch.Tensor], torch.Tensor],
    state: torch.Tensor,
    step: torch.Tensor,
) -> torch.Tensor:
    """Take one classical fourth-order Runge--Kutta step."""

    return timed_step(lambda _, x: derivative(x), None, state, step)


def timed_step(
    derivative: Callable[[torch.Tensor | None, torch.Tensor], torch.Tensor],
    time: torch.Tensor | None,
    state: torch.Tensor,
    step: torch.Tensor,
    *,
    initial_derivative: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate the four RK stages, skipping time arithmetic for autonomous systems."""
    middle = None if time is None else time + step / 2
    end = None if time is None else time + step
    k1 = derivative(time, state) if initial_derivative is None else initial_derivative
    k2 = derivative(middle, state + step * k1 / 2)
    k3 = derivative(middle, state + step * k2 / 2)
    k4 = derivative(end, state + step * k3)
    return state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
