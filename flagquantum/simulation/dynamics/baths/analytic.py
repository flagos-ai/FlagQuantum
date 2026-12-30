"""Thermal expansions for the Drude-Lorentz spectral density."""

from __future__ import annotations

import math

import torch


def parameters(
    lam: float | torch.Tensor,
    cutoff: float | torch.Tensor,
    temperature: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    values = (lam, cutoff, temperature)
    device = next(
        (x.device for x in values if isinstance(x, torch.Tensor)), torch.device("cpu")
    )
    if any(
        isinstance(x, complex) or (isinstance(x, torch.Tensor) and x.is_complex())
        for x in values
    ):
        raise ValueError("Drude parameters must be real")
    args = tuple(torch.as_tensor(x, device=device, dtype=torch.float64) for x in values)
    if any(x.ndim or not torch.isfinite(x) or x <= 0 for x in args):
        raise ValueError("Drude parameters must be positive finite scalars")
    return args[0], args[1], args[2]


def thermal(
    lam: torch.Tensor, g: torch.Tensor, t: torch.Tensor, method: str, order: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    if type(order) is not int or order < 0:
        raise ValueError("order must be a nonnegative integer")
    if method == "matsubara":
        phase = g / (2 * t)
        if phase >= math.pi / 2 and torch.sin(phase).abs() < math.sqrt(
            torch.finfo(t.dtype).eps
        ):
            raise ValueError("Drude and Matsubara poles nearly coincide")
        nu = (
            2 * math.pi * t * torch.arange(1, order + 1, device=t.device, dtype=t.dtype)
        )
        weight = torch.ones_like(nu)
        cot = 1 / torch.tan(phase)
    else:
        # Truncate the continued fraction for coth(x) at 2N levels.
        # The positive half of the symmetric Jacobi spectrum gives N pole pairs.
        if order < 1:
            raise ValueError("Padé order must be positive")
        odd = torch.arange(3, 4 * order + 3, 2, device=t.device, dtype=t.dtype)
        off = (odd[:-1] * odd[1:]).rsqrt()
        roots, vectors = torch.linalg.eigh(torch.diag(off, 1) + torch.diag(off, -1))
        roots = roots[order:]
        nu = 2 * t / roots
        weight = vectors[0, order:].square() / (3 * roots.square())
        if ((nu - g).abs() < 1e-8 * torch.maximum(nu, g)).any():
            raise ValueError("Drude and Padé poles nearly coincide")
        cot = 2 * t / g - (4 * t * g * weight / (nu.square() - g.square())).sum()
    first = lam * g * (cot - 1j)
    tail = 4 * lam * g * t * weight * nu / (nu.square() - g.square())
    return torch.cat((first[None], tail)), torch.cat((g[None], nu))


def drude_samples(
    lam: torch.Tensor, g: torch.Tensor, t: torch.Tensor, times: torch.Tensor
) -> torch.Tensor:
    """Evaluate the convergent positive-time series in bounded chunks."""
    if times[0] <= 0:
        raise ValueError("Drude correlation diverges at zero. Use positive times")
    order = math.ceil(
        max(36 / times[0].item(), 2 * g.item()) / (2 * math.pi * t.item())
    )
    if order > 200000:
        raise ValueError("Drude series too long. Increase the first sample time")
    eta, gamma = thermal(lam, g, t, "matsubara", order)
    total = torch.zeros_like(times, dtype=eta.dtype)
    for a, b in zip(torch.split(eta, 512), torch.split(gamma, 512), strict=True):
        total = total + (a * torch.exp(-times[:, None] * b)).sum(-1)
    return total


def drude_spectrum(
    lam: torch.Tensor, g: torch.Tensor, t: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """Two-sided power spectrum with its removable zero-frequency limit."""
    x = w.abs() / t
    ratio = torch.where(x == 0, t, w.abs() / (-torch.expm1(-x)))
    return (
        4
        * lam
        * g
        * ratio
        * torch.exp(torch.minimum(w / t, torch.zeros_like(w)))
        / (w.square() + g.square())
    )
