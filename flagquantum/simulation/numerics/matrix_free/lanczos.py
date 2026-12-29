"""Bounded Hermitian Lanczos iteration for a single local tensor."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RitzPair:
    value: float
    vector: torch.Tensor
    residual: float
    iterations: int
    converged: bool


@torch.no_grad()
def lowest_ritz_pair(
    apply: Callable[[torch.Tensor], torch.Tensor],
    initial: torch.Tensor,
    *,
    max_iterations: int,
    tolerance: float,
) -> RitzPair:
    """Find the smallest Ritz value accessible from the supplied seed.

    Assumes a Hermitian action. Convergence measures the absolute residual
    against the original action, not overlap with a global ground state.
    Storage is at most max_iterations local vectors plus the projection.
    """
    if max_iterations < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError(
            "Expected positive iterations and a finite positive tolerance."
        )
    if initial.dtype not in (
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        raise ValueError("Expected a single or double precision floating tensor.")
    norm = torch.linalg.vector_norm(initial)
    if not 0 < float(norm) < math.inf:
        raise ValueError("Expected a finite nonzero seed.")
    count = min(max_iterations, initial.numel())
    basis = initial.new_empty((count, initial.numel()))
    basis[0] = initial.reshape(-1) / norm
    tri = norm.new_zeros((count, count))
    eps = torch.finfo(norm.dtype).eps

    def action(x: torch.Tensor) -> torch.Tensor:
        y = apply(x.reshape_as(initial))
        if (
            y.shape != initial.shape
            or y.dtype != initial.dtype
            or y.device != initial.device
        ):
            raise ValueError("Operator changed tensor shape, dtype or device.")
        return y.reshape(-1)

    for j in range(count):
        q = basis[j]
        y = action(q)
        alpha = torch.vdot(q, y)
        tri[j, j] = alpha.real
        w = y - alpha.real * q
        if j:
            w = w - tri[j, j - 1] * basis[j - 1]
        # Two passes recover orthogonality even near invariant subspaces.
        active = basis[: j + 1]
        for _ in range(2):
            w = w - (active.conj() @ w) @ active
        beta = torch.linalg.vector_norm(w)
        scale = torch.linalg.vector_norm(y)
        if not bool(torch.isfinite(beta) & torch.isfinite(scale)):
            raise ValueError("Non-finite Lanczos action.")
        if alpha.is_complex() and bool(alpha.imag.abs() > 64 * eps * scale):
            raise ValueError("Expected a Hermitian action.")
        values, vectors = torch.linalg.eigh(tri[: j + 1, : j + 1])
        coeff = vectors[:, 0]
        stop = j + 1 == count or bool(beta <= eps * scale)
        if stop or bool(beta * coeff[-1].abs() <= tolerance):
            x = coeff.to(initial.dtype) @ active
            x = x / torch.linalg.vector_norm(x)
            residual = float(torch.linalg.vector_norm(action(x) - values[0] * x))
            if not math.isfinite(residual):
                raise ValueError("Non-finite Ritz residual.")
            if stop or residual <= tolerance:
                return RitzPair(
                    float(values[0]),
                    x.reshape_as(initial),
                    residual,
                    j + 1,
                    residual <= tolerance,
                )
        tri[j + 1, j] = tri[j, j + 1] = beta
        basis[j + 1] = w / beta
    raise RuntimeError("Lanczos iteration did not return a Ritz pair.")
