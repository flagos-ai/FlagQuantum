"""Fermionic hybridization spectra in units of hbar = kB = 1."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from flagquantum.core.dynamics import FermionicBath, LorentzianParameters

from .fitting import aaa


@dataclass(frozen=True, kw_only=True, eq=False)
class LorentzianBath(LorentzianParameters):
    """Lead with peak coupling and half width at half maximum bandwidth."""

    def decompose(self, method: str = "pade", *, order: int) -> FermionicBath:
        return expand(self, method, order)


@dataclass(frozen=True, kw_only=True, eq=False)
class SampledFermionicSpectrum:
    """Two-sided hybridization J(w) before Fermi weighting, integrated with dw/(2 pi)."""

    frequencies: Any
    values: Any
    temperature: float
    chemical_potential: float = 0.0

    def decompose(self, method: str, **options: Any) -> FermionicBath:
        from . import decompose

        return decompose(self, method, **options)


def _scalar(value: Any, device: torch.device) -> torch.Tensor:
    if torch.as_tensor(value).is_complex():
        raise ValueError("expected real lead parameters")
    x = torch.as_tensor(value, dtype=torch.float64, device=device)
    if x.ndim or not torch.isfinite(x):
        raise ValueError("expected finite scalar lead parameters")
    return x


def expand(bath: LorentzianParameters, method: str, order: int | None) -> FermionicBath:
    """Close the plus contour above the real axis and the minus contour below."""
    if (
        method not in ("pade", "matsubara")
        or type(order) is not int
        or order < int(method == "pade")
    ):
        raise ValueError("use positive pade order or nonnegative matsubara order")
    values = (
        bath.coupling,
        bath.bandwidth,
        bath.temperature,
        bath.chemical_potential,
        bath.chemical_potential if bath.center is None else bath.center,
    )
    device = next(
        (x.device for x in values if isinstance(x, torch.Tensor)), torch.device("cpu")
    )
    g, width, t, mu, center = (_scalar(x, device) for x in values)
    if g <= 0 or width <= 0 or t <= 0:
        raise ValueError("coupling, bandwidth and temperature must be positive")
    delta = center - mu
    z = delta + 1j * width
    if method == "pade":
        # Jacobi continued fraction for tanh(x/2) in 1/2 - tanh(x/2)/2.
        odd = torch.arange(1, 4 * order, 2, dtype=t.dtype, device=device)
        off = (odd[1:] * odd[:-1]).rsqrt()
        roots, vectors = torch.linalg.eigh(off.diag(1) + off.diag(-1))
        roots = roots[order:]
        nu = 2 * t / roots
        weights = vectors[0, order:].square() / roots.square()
    else:
        nu = (
            math.pi
            * t
            * torch.arange(1, 2 * order + 1, 2, dtype=t.dtype, device=device)
        )
        weights = torch.ones_like(nu)
    if torch.any((nu + 1j * delta - width).abs() <= 1e-8 * torch.maximum(nu, width)):
        raise ValueError("thermal and Lorentzian poles nearly coincide")
    if method == "pade":
        occupation = 0.5 - (2 * t * weights * z / (z.square() + nu.square())).sum()
    else:
        if abs(torch.cosh(z / (2 * t))) < 1e-8:
            raise ValueError("thermal and Lorentzian poles nearly coincide")
        occupation = 1 - torch.sigmoid(z / t) if delta >= 0 else torch.sigmoid(-z / t)
    tail = (
        1j
        * g
        * width.square()
        * t
        * weights
        / ((nu + 1j * delta).square() - width.square())
    )
    rate = torch.cat(((width - 1j * center)[None], nu - 1j * mu))
    peak = g * width / 2
    return FermionicBath(
        eta_plus=torch.cat(((peak * occupation)[None], tail)),
        eta_minus=torch.cat(((peak * (1 - occupation.conj()))[None], -tail.conj())),
        gamma_plus=rate,
        gamma_minus=rate.conj(),
    )


def _joint_prony(
    times: torch.Tensor, values: torch.Tensor, n: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit C+ and conjugated C- with a common complex recurrence."""
    if type(n) is not int or n < 1 or 2 * n > len(times):
        raise ValueError(
            "Prony needs n_modes pole pairs and at least 2*n_modes samples"
        )
    dt = (times[-1] - times[0]) / (len(times) - 1)
    if (
        times[0] < 0
        or dt <= 0
        or not torch.allclose(
            times,
            times[0] + dt * torch.arange(len(times), device=times.device),
            rtol=3e-7,
            atol=0,
        )
    ):
        raise ValueError("Prony requires uniform nonnegative times")
    windows = values.T.unfold(1, n + 1, 1).reshape(-1, n + 1)
    if torch.linalg.matrix_rank(windows[:, :-1]) < n:
        raise ValueError("rank deficient Prony fit")
    companion = values.new_ones(n - 1).diag(1)
    companion[-1] = torch.linalg.lstsq(windows[:, :-1], windows[:, -1]).solution
    roots = torch.linalg.eigvals(companion)
    if ((roots.abs() >= 1) | (roots.abs() == 0)).any():
        raise ValueError("unstable Prony fit")
    rates = -roots.log() / dt
    basis = torch.exp(-times[:, None] * rates)
    return torch.linalg.lstsq(basis, values).solution, rates


def fit(
    bath: SampledFermionicSpectrum,
    method: str,
    *,
    times: Any = None,
    n_modes: int | None = None,
    tolerance: float | None = None,
    max_terms: int | None = None,
) -> FermionicBath:
    from . import _data

    w = _data(bath.frequencies)
    j = _data(bath.values).to(w.device)
    t = _scalar(bath.temperature, w.device)
    mu = _scalar(bath.chemical_potential, w.device)
    if t.requires_grad or mu.requires_grad or t <= 0:
        raise ValueError(
            "fits need detached thermal parameters and positive temperature"
        )
    if (
        w.shape != j.shape
        or len(w) < 3
        or (w.diff() <= 0).any()
        or (j < 0).any()
        or j.max() <= 0
    ):
        raise ValueError(
            "expected increasing frequencies and matching nonnegative hybridization"
        )
    x = (w - mu) / t
    spectra = torch.stack((j * torch.sigmoid(-x), j * torch.sigmoid(x)), 1)
    if method == "aaa":
        tol = 1e-8 if tolerance is None else tolerance
        # AAA returns the negative-time phase convention. Conjugating the
        # occupied channel gives the required positive phase.
        channels = []
        for spectrum in spectra.T:
            eta, gamma = aaa(w, spectrum, tol, 64 if max_terms is None else max_terms)
            keep = eta != 0
            eta, gamma = eta[keep], gamma[keep]
            reconstructed = 2 * (eta / (gamma - 1j * w[:, None])).sum(1).real
            if (
                not torch.isfinite(reconstructed).all()
                or (reconstructed - spectrum).abs().max() > tol * spectrum.max()
            ):
                raise ValueError("AAA reconstruction failed for a fermionic channel")
            channels.append(dict(zip(gamma.tolist(), eta.tolist(), strict=True)))
        poles = list(dict.fromkeys([*channels[0], *channels[1]]))
        rates = (
            torch.tensor(poles, device=w.device, dtype=torch.complex128)
            .conj()
            .resolve_conj()
        )
        a, b = (
            rates.new_tensor([channel.get(p, 0j) for p in poles])
            for channel in channels
        )
        return FermionicBath(
            eta_plus=a.conj(), eta_minus=b, gamma_plus=rates, gamma_minus=rates.conj()
        )
    if method != "prony":
        raise ValueError("sampled fermionic spectra support aaa or prony")
    grid = _data(times).to(w.device)
    if len(grid) < 2:
        raise ValueError("supply a Prony time grid")
    weights = torch.cat((w.diff()[:1], w[2:] - w[:-2], w.diff()[-1:])) / (4 * math.pi)
    data = (weights[:, None] * spectra).to(torch.complex128)
    samples = torch.cat(
        [
            torch.exp(1j * chunk[:, None] * w) @ data
            for chunk in torch.split(grid, max(1, 1048576 // len(w)))
        ]
    )
    amplitudes, rates = _joint_prony(grid, samples, n_modes)
    return FermionicBath(
        eta_plus=amplitudes[:, 0],
        eta_minus=amplitudes[:, 1].conj(),
        gamma_plus=rates,
        gamma_minus=rates.conj(),
    )
