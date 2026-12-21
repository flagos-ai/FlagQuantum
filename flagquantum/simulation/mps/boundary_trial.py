"""Speculative boundary factors for short-range exact expansion sweeps."""

from __future__ import annotations

import torch


def predict_transfer(sites: list[torch.Tensor], *, right: bool) -> torch.Tensor:
    """Start with an identity environment at the inner edge of a local window.

    For a shallow unitary circuit the outgoing Gram matrix may forget the
    incoming environment up to scale. This is a trial, never a rank proof.
    """
    x = torch.cat(sites).cdouble()
    if right:
        x = x.transpose(1, 3).contiguous()
    n = x.shape[1]
    eye = torch.eye(n, device=x.device, dtype=x.dtype)
    gram = eye
    for site in x.unbind():
        a = site.reshape(2 * n, n)
        gram = a.mH @ (gram @ site.reshape(n, 2 * n)).reshape(2 * n, n)
    finite = torch.isfinite(torch.view_as_real(gram)).all()
    # Use the batched solver even for one matrix.
    upper, info = torch.linalg.cholesky_ex(
        torch.where(finite, gram, eye)[None], upper=True
    )
    norm = torch.linalg.vector_norm(upper)
    good = finite & (info == 0).all() & torch.isfinite(norm) & (norm > 0)
    scaled = upper * ((n**0.5 if right else 1.0) / norm)
    out = torch.where(good, scaled, 0).cfloat()
    return out.mT.contiguous() if right else out


def verify_transfer(
    actual: torch.Tensor, trial: torch.Tensor, *, right: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check the entire rounded outgoing matrix, allowing only a positive scale."""
    a, b = actual.cdouble(), trial.cdouble()
    if right:
        a, b = a.mT, b.mT
    x, y = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    ratio = x / y
    error = torch.linalg.vector_norm(a - ratio * b)
    valid = (
        torch.isfinite(ratio)
        & (ratio > 0.999)
        & (ratio < 1.001)
        & torch.isfinite(error)
        & (error <= 1e-7 * x)
    )
    # A norm-only test can hide an order-one error in a weak direction.
    # Check the change of basis without forming an explicit inverse.
    valid = valid & (b.diagonal(dim1=-2, dim2=-1).abs() > 0).all()
    eye = torch.eye(b.shape[-1], device=b.device, dtype=b.dtype)
    change = torch.linalg.solve_triangular(
        torch.where(valid, ratio * b, eye),
        torch.where(valid, a, eye),
        upper=True,
        left=False,
    )
    valid = valid & ((change - eye).abs().amax() <= 1e-5)
    return valid, torch.where(valid, ratio, 1.0).reshape(1)
