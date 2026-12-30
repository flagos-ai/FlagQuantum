"""Bind Hamiltonian terms and apply drives at physical RK stage times."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from flagquantum.core.drives import DrivenHamiltonian, TimeDependent
from flagquantum.simulation.numerics.matrix_free.hamiltonian import PauliSum

from .integrators import SUBSTEPS_PER_INTERVAL
from .torch.integrators.runge_kutta import timed_step

Operator = torch.Tensor | PauliSum
Drive = tuple[Operator, Callable[[torch.Tensor], Any]]


def split(
    value: Any, bind: Callable[[Any], Operator], rho: torch.Tensor
) -> tuple[Operator, tuple[Drive, ...]]:
    """Preserve a static Pauli sum and bind each driven term only once."""
    terms = value.terms if isinstance(value, DrivenHamiltonian) else (value,)
    static = []
    drives = []
    for term in terms:
        if isinstance(term, TimeDependent):
            drives.append((bind(term.operator), term.coefficient))
        else:
            static.append(term)
    h = bind(sum(static[1:], static[0])) if static else rho.new_zeros(rho.shape[-2:])
    return h, tuple(drives)


def stage_derivative(
    derivative: Callable[[torch.Tensor], torch.Tensor], drives: tuple[Drive, ...]
) -> Callable[[torch.Tensor | None, torch.Tensor], torch.Tensor]:
    """Bind a commutator evaluated at the physical time of each RK stage."""
    if not drives:
        return lambda _, x: derivative(x)

    def rhs(t: torch.Tensor | None, x: torch.Tensor) -> torch.Tensor:
        assert t is not None
        out = derivative(x)
        flat = x.reshape(-1, *x.shape[-2:])
        for op, coefficient in drives:
            raw = coefficient(t)
            if isinstance(raw, (bool, complex)) or (
                isinstance(raw, torch.Tensor)
                and (raw.is_complex() or raw.dtype == torch.bool)
            ):
                raise ValueError("drive coefficient must be a finite real scalar")
            c = torch.as_tensor(raw, device=t.device, dtype=t.dtype)
            if c.ndim or not torch.isfinite(c):
                raise ValueError("drive coefficient must be a finite real scalar")
            comm = (
                op.commutator(flat)
                if isinstance(op, PauliSum)
                else op @ flat - flat @ op
            )
            out = out - 1j * c * comm.reshape_as(x)
        return out

    return rhs


def advance(
    derivative: Callable[[torch.Tensor], torch.Tensor],
    drives: tuple[Drive, ...],
    state: torch.Tensor,
    start: torch.Tensor,
    duration: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Integrate a time-dependent commutator alongside the static generator."""

    rhs = stage_derivative(derivative, drives)
    dt = duration / SUBSTEPS_PER_INTERVAL
    for j in range(SUBSTEPS_PER_INTERVAL):
        state = timed_step(rhs, start + j * dt, state, dt)
    return state, 0.0
