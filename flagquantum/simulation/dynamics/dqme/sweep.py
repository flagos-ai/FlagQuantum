"""Vectorized static open-system propagation over parameter points."""

from __future__ import annotations

from dataclasses import replace

import torch

from .evolution import Problem, check_finite, propagate_tensors
from .generator import Operator


def _dense(op: Operator) -> torch.Tensor:
    if isinstance(op, torch.Tensor):
        return op
    return op @ torch.eye(op.dimension, device=op.device, dtype=op.dtype)


def batch(problems: list[Problem]) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Build the shared hierarchy topology once for each mapped RK4 solve."""
    base = problems[0]

    def stack(operators: list[tuple[Operator, ...]]) -> tuple[torch.Tensor, ...]:
        return tuple(
            torch.stack([_dense(x) for x in group])
            for group in zip(*operators, strict=True)
        )

    def one(
        h: torch.Tensor,
        initial: torch.Tensor,
        couplings: tuple[torch.Tensor, ...],
        coefficients: tuple[torch.Tensor, ...],
        collapse: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor]:
        assert len(coefficients) == 3
        p = replace(
            base,
            hamiltonian=h,
            initial=initial,
            couplings=couplings,
            coefficients=coefficients,
            collapse=collapse,
        )
        physical, _, history, finite = propagate_tensors(p)
        return physical, history, finite

    states, snapshots, finite = torch.vmap(one)(
        torch.stack([_dense(p.hamiltonian) for p in problems]),
        torch.stack([p.initial for p in problems]),
        stack([p.couplings for p in problems]),
        stack([p.coefficients for p in problems]),
        stack([p.collapse for p in problems]),
    )
    check_finite(finite)
    return states, snapshots
