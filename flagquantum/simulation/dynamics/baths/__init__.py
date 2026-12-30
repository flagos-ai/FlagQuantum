"""Solver-independent exponential bath preparation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, overload

import torch

from flagquantum.core.dynamics import BosonicBath, DrudeParameters, FermionicBath

from .analytic import drude_samples, drude_spectrum, parameters, thermal
from .fermionic import LorentzianBath, SampledFermionicSpectrum, expand
from .fermionic import fit as fit_fermionic
from .fitting import aaa, prony


@dataclass(frozen=True, eq=False)
class ExponentialBath(BosonicBath):
    """Finite C(t) for nonnegative t, with optional fit diagnostics."""

    eta: torch.Tensor
    gamma: torch.Tensor
    method: str
    relative_error: float | None = None
    fit_interval: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if (
            self.eta.ndim != 1
            or self.eta.shape != self.gamma.shape
            or not self.eta.numel()
        ):
            raise ValueError("expected equal nonempty vectors of amplitudes and rates")
        if (
            not torch.isfinite(self.eta).all()
            or not torch.isfinite(self.gamma).all()
            or (self.gamma.real <= 0).any()
        ):
            raise ValueError("expected finite coefficients and positive decay rates")
        rates = set(self.gamma.detach().cpu().tolist())
        if len(rates) != self.gamma.numel() or any(
            r.conjugate() not in rates for r in rates
        ):
            raise ValueError("expected distinct rates with conjugate partners")

    @property
    def n_modes(self) -> int:
        return self.gamma.numel()

    def correlation(self, times: Any) -> torch.Tensor:
        t = torch.as_tensor(times, device=self.gamma.device, dtype=torch.float64)
        if (t < 0).any() or not torch.isfinite(t).all():
            raise ValueError("correlation requires finite nonnegative times")
        return (self.eta * torch.exp(-t[..., None] * self.gamma)).sum(-1)

    def power_spectrum(self, frequencies: Any) -> torch.Tensor:
        w = torch.as_tensor(frequencies, device=self.gamma.device, dtype=torch.float64)
        return 2 * (self.eta / (self.gamma - 1j * w[..., None])).sum(-1).real

    def diagnostics(self) -> dict[str, Any]:
        return dict(
            method=self.method,
            n_modes=self.n_modes,
            relative_max_error=self.relative_error,
            fit_interval=self.fit_interval,
            min_decay=self.gamma.real.min().item(),
        )


class _Source:
    def decompose(self, method: str, **options: Any) -> ExponentialBath:
        return decompose(self, method, **options)


@dataclass(frozen=True, kw_only=True, eq=False)
class DrudeLorentzBath(DrudeParameters, _Source):
    """Drude-Lorentz spectrum with physical parameters in units of hbar = kB = 1."""


@dataclass(frozen=True, eq=False)
class SampledCorrelation(_Source):
    times: Any
    values: Any


@dataclass(frozen=True, eq=False)
class SampledSpectrum(_Source):
    frequencies: Any
    values: Any


def _data(value: Any, complex_data: bool = False) -> torch.Tensor:
    if value is None:
        raise ValueError("supply a sample grid for this decomposition")
    if not complex_data and torch.as_tensor(value).is_complex():
        raise ValueError("expected real samples")
    v = torch.as_tensor(
        value, dtype=torch.complex128 if complex_data else torch.float64
    )
    if v.ndim != 1 or not torch.isfinite(v).all() or v.requires_grad:
        raise ValueError("fit inputs must be finite, one-dimensional and detached")
    return v


@overload
def decompose(
    bath: _Source,
    method: str,
    *,
    order: int | None = None,
    times: Any = None,
    n_modes: int | None = None,
    frequencies: Any = None,
    tolerance: float | None = None,
    max_terms: int | None = None,
) -> ExponentialBath: ...


@overload
def decompose(
    bath: LorentzianBath | SampledFermionicSpectrum,
    method: str,
    *,
    order: int | None = None,
    times: Any = None,
    n_modes: int | None = None,
    frequencies: Any = None,
    tolerance: float | None = None,
    max_terms: int | None = None,
) -> FermionicBath: ...


def decompose(
    bath: _Source | LorentzianBath | SampledFermionicSpectrum,
    method: str,
    *,
    order: int | None = None,
    times: Any = None,
    n_modes: int | None = None,
    frequencies: Any = None,
    tolerance: float | None = None,
    max_terms: int | None = None,
) -> ExponentialBath | FermionicBath:
    """Prepare one bath using a thermal series, a time fit or a frequency fit."""
    allowed = {
        "matsubara": {"order"},
        "pade": {"order"},
        "prony": {"times", "n_modes"},
        "aaa": {"frequencies", "tolerance", "max_terms"},
    }
    if method not in allowed:
        raise ValueError("choose matsubara, pade, prony or aaa")
    options = dict(
        order=order,
        times=times,
        n_modes=n_modes,
        frequencies=frequencies,
        tolerance=tolerance,
        max_terms=max_terms,
    )
    supplied = {k for k, v in options.items() if v is not None}
    if supplied - allowed[method]:
        raise TypeError(
            f"unexpected {method} options: {sorted(supplied - allowed[method])}"
        )
    if isinstance(bath, LorentzianBath):
        return expand(bath, method, order)
    if isinstance(bath, SampledFermionicSpectrum):
        if frequencies is not None:
            raise TypeError("sampled inputs own their frequency grid")
        return fit_fermionic(
            bath,
            method,
            times=times,
            n_modes=n_modes,
            tolerance=tolerance,
            max_terms=max_terms,
        )
    args = None
    if isinstance(bath, DrudeLorentzBath):
        args = parameters(bath.reorganization_energy, bath.cutoff, bath.temperature)
        if method in ("matsubara", "pade"):
            eta, gamma = thermal(*args, method, order)
            return ExponentialBath(eta, gamma, method)
        if any(x.requires_grad for x in args):
            raise ValueError("adaptive fits require detached bath parameters")
        grid = _data(times if method == "prony" else frequencies).to(args[0].device)
        if method == "prony" and grid.numel() and grid[0] == 0:
            grid = grid[1:]
        data = None
    elif isinstance(bath, SampledCorrelation) and method == "prony" and times is None:
        grid, data = _data(bath.times), _data(bath.values, True)
    elif isinstance(bath, SampledSpectrum) and method == "aaa" and frequencies is None:
        grid, data = _data(bath.frequencies), _data(bath.values)
    else:
        raise TypeError(
            "use a DrudeLorentzBath, SampledCorrelation for prony or SampledSpectrum for aaa. Sampled inputs own their grid"
        )
    if grid.numel() < 2 or (grid.diff() <= 0).any():
        raise ValueError("provide a strictly increasing sample grid")
    if method == "prony":
        uniform = torch.linspace(
            grid[0], grid[-1], grid.numel(), device=grid.device, dtype=grid.dtype
        )
        if grid[0] < 0 or not torch.allclose(
            grid, uniform, rtol=3e-7, atol=1e-10 * (grid[1] - grid[0]).item()
        ):
            raise ValueError("Prony needs uniformly spaced nonnegative times")
        if data is None:
            # Evaluate the physical model on the double-precision grid to avoid
            # injecting single-precision time jitter into the recurrence.
            grid = uniform
    if data is None:
        assert args is not None
        data = (
            drude_samples(*args, grid)
            if method == "prony"
            else drude_spectrum(*args, grid)
        )
    data = data.to(grid.device)
    if grid.shape != data.shape:
        raise ValueError("sample grid and values must have equal lengths")
    tol = 1e-8 if tolerance is None else tolerance
    if method == "prony":
        eta, gamma = prony(grid, data, n_modes)
    else:
        eta, gamma = aaa(grid, data, tol, 64 if max_terms is None else max_terms)
    result = ExponentialBath(eta, gamma, method)
    fit = result.correlation(grid) if method == "prony" else result.power_spectrum(grid)
    error = ((fit - data).abs().max() / data.abs().max()).item()
    if not torch.isfinite(fit).all() or (method == "aaa" and error > tol):
        raise ValueError(f"{method} reconstruction failed with relative error {error}")
    return ExponentialBath(eta, gamma, method, error, (grid[0].item(), grid[-1].item()))
