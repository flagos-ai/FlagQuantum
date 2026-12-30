"""Exponential decompositions of a stationary bosonic bath, with hbar = kB = 1."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from flagquantum.core.dynamics import BosonicBath, DrudeParameters, Interaction

from ..baths import DrudeLorentzBath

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
        reservoirs.append(coefficients(bath, dtype, device))
    counts = tuple(len(rates) for _, _, rates in reservoirs)
    if not reservoirs:
        empty = torch.empty(0, dtype=dtype, device=device)
        return (), (empty, empty, empty)
    if len(reservoirs) == 1:
        return counts, reservoirs[0]
    eta, right, gamma = zip(*reservoirs, strict=True)
    return counts, (torch.cat(eta), torch.cat(right), torch.cat(gamma))
