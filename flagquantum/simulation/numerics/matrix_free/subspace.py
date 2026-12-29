"""Bounded thick-restart Lanczos and diagonal Davidson for Hermitian actions."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from .lanczos import RitzPair, _reorthogonalize, validate_krylov_dim

Action = Callable[[torch.Tensor], torch.Tensor]


def _assess(
    x: torch.Tensor, apply: Action, verify: Action | None, step: int, tolerance: float
) -> tuple[RitzPair, torch.Tensor]:
    """Measure the actual rounded vector independently of the projection."""
    x = x / x.norm()
    wide = torch.complex128 if x.is_complex() else torch.float64
    v = x.to(wide)
    y = verify(v) if verify is not None else apply(x).to(wide)
    if y.shape != v.shape or y.dtype != v.dtype or y.device != v.device:
        raise ValueError("Invalid verification action.")
    value = torch.vdot(v.flatten(), y.flatten()).real / v.norm().square()
    correction = y - value * v
    residual = float(correction.norm())
    if not math.isfinite(residual):
        raise ValueError("Non-finite Ritz residual.")
    return RitzPair(
        float(value), x, residual, step, residual <= tolerance
    ), correction.flatten().to(x.dtype)


def _davidson_direction(
    active: torch.Tensor,
    residual: torch.Tensor,
    diagonal: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    """Regularize poles and preserve the residual at nearly resonant entries."""
    gap = value.to(diagonal.dtype) - diagonal
    floor = torch.finfo(gap.dtype).eps ** 0.5 * value.abs().clamp_min(1)
    corrected = residual / torch.where(gap.abs() > floor, gap, -floor.to(gap.dtype))
    direction = _reorthogonalize(active, corrected)
    # An exact diagonal can map the correction back into the basis.
    if bool(direction.norm() <= torch.finfo(gap.dtype).eps ** 0.5 * corrected.norm()):
        return _reorthogonalize(active, residual)
    return direction


def _project(
    active: torch.Tensor,
    y: torch.Tensor,
    projected: torch.Tensor,
    images: torch.Tensor | None,
) -> torch.Tensor:
    """Extend the small Hermitian problem and return the raw Rayleigh quotient."""
    j = active.shape[0] - 1
    if images is not None:
        images[j] = y
        column = (active @ y.conj()).conj()
        projected[: j + 1, j] = column
        projected[j, : j + 1] = column.conj()
    # Lanczos already filled the couplings from the recurrence. Recomputing
    # them with long single-precision dot products loses accuracy.
    q = active[j].to(projected.dtype)
    alpha = torch.vdot(q, y.to(projected.dtype)) / torch.vdot(q, q).real
    projected[j, j] = alpha.real.to(projected.dtype)
    return alpha


def _advance_projection(
    active: torch.Tensor,
    images: torch.Tensor | None,
    projected: torch.Tensor,
    values: torch.Tensor,
    vectors: torch.Tensor,
    length: torch.Tensor,
    capacity: int,
) -> int:
    """Make room for the next direction, rotating the basis only at capacity."""
    n = active.shape[0]
    if n < capacity:
        if images is None:
            projected[n, n - 1] = projected[n - 1, n] = length
        return n
    keep = min(2, capacity - 1)
    rotate = vectors[:, :keep].T.to(active.dtype)
    active[:keep] = rotate @ active
    projected.zero_()
    projected.diagonal()[:keep] = values[:keep]
    if images is not None:
        images[:keep] = rotate @ images
    else:
        # H Q = Q D + q_next beta z_last for retained Ritz columns.
        coupling = length * vectors[-1, :keep]
        projected[keep, :keep] = coupling
        projected[:keep, keep] = coupling.conj()
    return keep


@torch.no_grad()
def subspace_pair(
    apply: Action,
    initial: torch.Tensor,
    *,
    max_iterations: int,
    tolerance: float,
    krylov_dim: int | None = None,
    verify: Action | None = None,
    diagonal: torch.Tensor | None = None,
) -> RitzPair:
    """Expand a Lanczos basis or cache its images for preconditioned Davidson.

    At capacity retain the two lowest Ritz vectors and expand along the
    orthogonalized residual. The Lanczos relation gives a common residual
    direction for all retained vectors. Davidson needs explicit images because
    its preconditioner changes that direction.
    """
    validate_krylov_dim(krylov_dim)
    if max_iterations < 1 or not 0 < tolerance < math.inf:
        raise ValueError("Invalid subspace solve budget or tolerance.")
    norm = initial.norm()
    if not 0 < float(norm) < math.inf:
        raise ValueError("Expected a finite nonzero seed.")
    size = initial.numel()
    capacity = min(size, krylov_dim or 16, max_iterations)
    basis = initial.new_empty((capacity, size))
    images = None
    if diagonal is not None:
        if (
            diagonal.shape != initial.shape
            or diagonal.is_complex()
            or diagonal.device != initial.device
        ):
            raise ValueError("Expected a matching real diagonal.")
        diagonal = diagonal.flatten().to(initial.real.dtype)
        images = torch.empty_like(basis)
    wide = torch.complex128 if initial.is_complex() else torch.float64
    projected = torch.zeros((capacity, capacity), device=initial.device, dtype=wide)
    basis[0] = initial.flatten() / norm
    eps = torch.finfo(norm.dtype).eps
    j = 0
    for step in range(1, max_iterations + 1):
        active = basis[: j + 1]
        y = apply(basis[j].view_as(initial))
        if (
            y.shape != initial.shape
            or y.dtype != initial.dtype
            or y.device != initial.device
        ):
            raise ValueError("Operator changed tensor shape, dtype or device.")
        y = y.flatten()
        alpha = _project(active, y, projected, images)
        values, vectors = torch.linalg.eigh(projected[: j + 1, : j + 1])
        coeff = vectors[:, 0].to(initial.dtype)
        if images is None:
            direction = _reorthogonalize(active, y - alpha.real * basis[j])
            estimate = direction.norm() * coeff[-1].abs()
        else:
            residual = coeff @ images[: j + 1] - values[0] * (coeff @ active)
            estimate = residual.norm()
            assert diagonal is not None
            direction = _davidson_direction(active, residual, diagonal, values[0])
            del residual
        scale = y.norm()
        del y
        length = direction.norm()
        magnitude, beta, error, imag = torch.stack(
            (
                scale,
                length,
                estimate,
                scale.new_zeros(()) if not alpha.is_complex() else alpha.imag,
            )
        ).tolist()
        if (
            not all(math.isfinite(t) for t in (magnitude, beta, error, imag))
            or abs(imag) > 64 * eps * magnitude
        ):
            raise ValueError("Expected a finite Hermitian action.")
        stop = step == max_iterations or j + 1 == size or capacity == 1 or beta == 0
        # A rounded action can have a small projected residual but a much
        # larger true residual. Near that floor, start a fresh recurrence from
        # the verified residual. Release the basis before the wider action.
        refresh = (
            images is None
            and verify is not None
            and (
                error <= tolerance
                or (j + 1 >= min(8, capacity) and error <= 32 * eps * magnitude)
            )
        )
        if stop or refresh or error <= tolerance:
            x = (coeff @ active).view_as(initial)
            if stop or refresh:
                del active, basis, images, direction
            pair, correction = _assess(x, apply, verify, step, tolerance)
            del x
            if stop or pair.converged:
                return pair
            if refresh:
                capacity = min(capacity, max_iterations - step + 1)
                basis = initial.new_empty((capacity, size))
                images = None
                basis[0] = pair.vector.flatten()
                basis[1] = correction / pair.residual
                projected.zero_()
                projected[0, 0] = pair.value
                projected[0, 1] = projected[1, 0] = pair.residual
                j = 1
                del pair, correction
                continue
            del pair, correction
        j = _advance_projection(
            active, images, projected, values, vectors, length, capacity
        )
        basis[j] = direction / length
        del direction, active
    raise RuntimeError("Empty subspace solve.")
