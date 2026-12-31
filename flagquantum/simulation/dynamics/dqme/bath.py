"""Exponential decompositions of a stationary bath, with hbar = kB = 1."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from flagquantum.core.dynamics import (
    BosonicBath,
    DrudeParameters,
    FermionicBath,
    Interaction,
    LorentzianParameters,
)

from ..baths import DrudeLorentzBath
from ..baths.fermionic import expand

Scalar = float | complex | torch.Tensor


def _vector(
    values: Sequence[Scalar] | torch.Tensor, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        result = values.to(device=device, dtype=dtype)
    elif len(values):
        result = torch.stack(
            [torch.as_tensor(x, device=device, dtype=dtype) for x in values]
        )
    else:
        raise ValueError("empty bath")
    if result.ndim != 1 or not result.numel() or not torch.isfinite(result).all():
        raise ValueError("bath vectors must be finite, nonempty and one-dimensional")
    return result


def coefficients(
    bath: BosonicBath, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match poles once during preparation, preserving live tensor gradients."""

    eta, gamma = _vector(bath.eta, dtype, device), _vector(bath.gamma, dtype, device)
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


def _fermion(
    bath: FermionicBath, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    plus, minus, gp, gm = (
        _vector(v, dtype, device)
        for v in (bath.eta_plus, bath.eta_minus, bath.gamma_plus, bath.gamma_minus)
    )
    if not (plus.shape == minus.shape == gp.shape == gm.shape):
        raise ValueError("fermionic eta and gamma channels require equal lengths")
    if not (gp.real > 0).all() or not (gm.real > 0).all():
        raise ValueError("fermionic poles require positive real parts")
    poles = gp.detach().cpu().tolist()
    positions = {v: i for i, v in enumerate(gm.detach().cpu().tolist())}
    if len(set(poles)) != len(poles) or len(positions) != len(poles):
        raise ValueError("combine duplicate fermionic bath poles within each channel")
    try:
        order = [positions[v.conjugate()] for v in poles]
    except KeyError as exc:
        raise ValueError(
            "fermionic plus and minus poles require conjugate partners"
        ) from exc
    minus = minus[order]
    return (
        torch.cat((plus, minus)),
        torch.cat((minus, plus)).conj(),
        torch.cat((gp, gm[order])),
    )


def independent_modes(
    interactions: Sequence[Interaction],
    dtype: torch.dtype,
    device: torch.device,
    *,
    order: int | None = None,
) -> tuple[tuple[int, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Match poles within each bath before assigning disjoint mode indices."""
    reservoirs = []
    for item in interactions:
        bath = item.bath
        if isinstance(bath, LorentzianParameters):
            if order is None:
                raise TypeError(
                    "pass DQME(tolerance=...) or call bath.decompose(...) first"
                )
            bath = expand(bath, "pade", order)
        if isinstance(bath, DrudeParameters):
            if order is None:
                raise TypeError(
                    "pass DQME(tolerance=...) or call bath.decompose(...) first"
                )
            bath = DrudeLorentzBath(
                reorganization_energy=bath.reorganization_energy,
                cutoff=bath.cutoff,
                temperature=bath.temperature,
            ).decompose("pade", order=order)
        reservoirs.append(
            _fermion(bath, dtype, device)
            if isinstance(bath, FermionicBath)
            else coefficients(bath, dtype, device)
        )
    counts = tuple(len(rates) for _, _, rates in reservoirs)
    if not reservoirs:
        empty = torch.empty(0, dtype=dtype, device=device)
        return (), (empty, empty, empty)
    if len(reservoirs) == 1:
        return counts, reservoirs[0]
    eta, right, gamma = zip(*reservoirs, strict=True)
    return counts, (torch.cat(eta), torch.cat(right), torch.cat(gamma))
