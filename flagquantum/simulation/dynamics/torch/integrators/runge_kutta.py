from __future__ import annotations

from collections.abc import Callable

import torch


def _runge_kutta_4_step(
    derivative: Callable[[torch.Tensor], torch.Tensor],
    state: torch.Tensor,
    step: torch.Tensor,
) -> torch.Tensor:
    """Take one classical fourth-order Runge--Kutta step."""

    k1 = derivative(state)
    k2 = derivative(state + step * k1 / 2)
    k3 = derivative(state + step * k2 / 2)
    k4 = derivative(state + step * k3)
    return state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
