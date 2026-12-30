"""System-only operator insertions on an extended Markovian hierarchy."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import torch

from flagquantum.core._register import RegisterLayout

from ..problem import _normalize_times
from ..registers import operator_matrix
from .checkpoint import HierarchyState
from .evolution import Problem, propagate


class Spectrum(NamedTuple):
    """Angular frequencies and real finite-window spectral values."""

    frequencies: torch.Tensor
    values: torch.Tensor


@dataclass(frozen=True, eq=False)
class CorrelationResult:
    """Complex two-time response, delay first with optional batch axis."""

    time: float
    delays: torch.Tensor
    values: torch.Tensor
    maximum_relative_defect: float

    def spectrum(self, frequencies: Any = None) -> Spectrum:
        """Return twice the real integral of exp(+i omega tau) C(tau) by trapezoids."""
        t = self.delays
        if len(t) < 2 or t[0] != 0:
            raise ValueError("spectrum requires at least two delays starting at zero")
        if frequencies is None:
            dt = t[-1] / (len(t) - 1)
            if not torch.allclose(
                t, torch.arange(len(t), device=t.device) * dt, rtol=1e-5, atol=0
            ):
                raise ValueError("supply angular frequencies for nonuniform delays")
            omega = torch.fft.fftshift(
                torch.fft.fftfreq(len(t), device=t.device, dtype=t.dtype)
            ) * (2 * math.pi / dt)
            weights = torch.ones_like(t)
            weights[0] = weights[-1] = 0.5
            weighted = self.values * weights.reshape(
                -1, *([1] * (self.values.ndim - 1))
            )
            data = (
                torch.fft.fftshift(
                    torch.fft.ifft(weighted, dim=0, norm="forward"), dim=0
                )
                * dt
            )
        else:
            omega = torch.as_tensor(frequencies, dtype=t.dtype, device=t.device)
            if omega.ndim != 1 or not omega.numel() or not torch.isfinite(omega).all():
                raise ValueError("frequencies must be a finite vector")
            weights = torch.diff(t)
            weights = torch.nn.functional.pad(
                weights, (0, 1)
            ) + torch.nn.functional.pad(weights, (1, 0))
            data = torch.cat(
                [
                    (torch.exp(1j * w[:, None] * t) * (weights / 2)) @ self.values
                    for w in torch.split(omega, 256)
                ]
            )
        return Spectrum(omega, 2 * data.real)


def correlation(
    problem: Problem,
    layout: RegisterLayout,
    origin: HierarchyState,
    a: Any,
    b: Any,
    delays: Any,
    side: str,
) -> CorrelationResult:
    """Left insertion yields <A(t+tau) B(t)>. Right insertion reverses the order."""
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    t = problem.times
    tau = _normalize_times(
        delays, device=t.device, real_dtype=t.dtype, allow_gradients=False
    )
    if tau[0] < 0:
        raise ValueError("delays must be nonnegative")
    offset = int(tau[0] > 0)
    grid = torch.cat((tau.new_zeros(offset), tau)) + origin.time
    if not torch.isfinite(grid).all() or (grid.diff() <= 0).any():
        raise ValueError(
            "absolute times must remain finite and distinct at the working precision"
        )
    left = operator_matrix(a, layout, problem.initial, field="correlation A")
    right = operator_matrix(b, layout, problem.initial, field="correlation B")
    inserted = right @ origin.blocks if side == "left" else origin.blocks @ right
    response = replace(
        problem,
        initial=inserted[0],
        initial_blocks=inserted,
        times=grid,
        store_hierarchy="none",
        compression=None,
    )
    rho, defect, _ = propagate(response)
    values = torch.einsum("...ij,ji->...", rho[offset:], left)
    return CorrelationResult(origin.time, tau, values, defect)
