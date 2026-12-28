"""Exponential decompositions of a stationary bosonic bath, with hbar = kB = 1."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from flagquantum.core.dynamics import BosonicBath, DrudeLorentzBath, Interaction

Scalar = float | complex | torch.Tensor


def coefficients(
    bath: BosonicBath, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match poles once during preparation, preserving live tensor gradients."""

    def vector(values: Sequence[Scalar] | torch.Tensor) -> torch.Tensor:
        if isinstance(values, torch.Tensor):
            result = values.to(device=device, dtype=dtype)
        elif len(values):
            result = torch.stack(
                [torch.as_tensor(x, device=device, dtype=dtype) for x in values]
            )
        else:
            raise ValueError("empty bath")
        if result.ndim != 1 or not result.numel() or not torch.isfinite(result).all():
            raise ValueError(
                "bath vectors must be finite, nonempty and one-dimensional"
            )
        return result

    eta, gamma = vector(bath.eta), vector(bath.gamma)
    if eta.shape != gamma.shape or not (gamma.real > 0).all():
        raise ValueError("each eta requires a gamma with positive real part")
    poles = gamma.detach().cpu().tolist()
    if len(set(poles)) != len(poles):
        raise ValueError("combine duplicate bath poles before planning")
    positions = {pole: i for i, pole in enumerate(poles)}
    try:
        pairs = [positions[pole.conjugate()] for pole in poles]
    except KeyError as exc:
        raise ValueError("complex bath poles require conjugate partners") from exc
    return eta, eta[pairs].conj(), gamma


def drude_lorentz(
    reorganization: float | torch.Tensor,
    cutoff: float | torch.Tensor,
    temperature: float | torch.Tensor,
    *,
    matsubara: int,
) -> BosonicBath:
    """Truncate the Drude-Lorentz Matsubara series after the requested extra poles.

    J(w) = 2 lambda gamma w / (w^2 + gamma^2). No tail correction is applied.
    """
    if type(matsubara) is not int or matsubara < 0:
        raise ValueError("matsubara must be a nonnegative integer")
    values = (reorganization, cutoff, temperature)
    anchor = next((x for x in values if isinstance(x, torch.Tensor)), None)
    device = anchor.device if anchor is not None else torch.device("cpu")
    dtype = (
        torch.float32
        if anchor is not None and anchor.dtype == torch.float32
        else torch.float64
    )
    if any(isinstance(x, torch.Tensor) and x.is_complex() for x in values):
        raise ValueError("Drude parameters must be real")
    lam, g, t = (torch.as_tensor(x, device=device, dtype=dtype) for x in values)
    if any(x.ndim or not torch.isfinite(x) or x <= 0 for x in (lam, g, t)):
        raise ValueError("Drude parameters must be positive finite scalars")
    phase = g / (2 * t)
    if phase >= math.pi / 2 and torch.sin(phase).abs() < math.sqrt(
        torch.finfo(dtype).eps
    ):
        raise ValueError("Drude and Matsubara poles nearly coincide")
    nu = 2 * math.pi * t * torch.arange(1, matsubara + 1, device=device, dtype=dtype)
    first = lam * g * (1 / torch.tan(phase) - 1j)
    tail = 4 * lam * g * t * nu / (nu.square() - g.square())
    return BosonicBath(torch.cat((first[None], tail)), torch.cat((g[None], nu)))


def independent_modes(
    interactions: Sequence[Interaction],
    matsubara: int | None,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[tuple[int, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Match poles within each bath before assigning disjoint mode indices."""
    reservoirs = []
    expanded = False
    for interaction in interactions:
        bath = interaction.bath
        if isinstance(bath, DrudeLorentzBath):
            if matsubara is None:
                raise ValueError("DrudeLorentzBath requires DQME(matsubara=...)")
            bath = drude_lorentz(
                bath.reorganization_energy,
                bath.cutoff,
                bath.temperature,
                matsubara=matsubara,
            )
            expanded = True
        reservoirs.append(coefficients(bath, dtype, device))
    if matsubara is not None and not expanded:
        raise ValueError("matsubara only applies to DrudeLorentzBath")
    counts = tuple(len(rates) for _, _, rates in reservoirs)
    if len(reservoirs) == 1:
        return counts, reservoirs[0]
    eta, right, gamma = zip(*reservoirs, strict=True)
    return counts, (torch.cat(eta), torch.cat(right), torch.cat(gamma))
