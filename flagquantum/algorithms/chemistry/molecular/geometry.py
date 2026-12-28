"""Cartesian geometry searches with a user-supplied total energy in hartree."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from flagquantum.simulation.numerics.finite_differences import (
    central_difference_gradient,
)

from .integrals import MolecularGeometry

Energy = Callable[[MolecularGeometry], float]


def _evaluate(energy: Energy, geometry: MolecularGeometry) -> float:
    value = float(energy(geometry))
    if not math.isfinite(value):
        raise ValueError("the molecular energy must be finite")
    return value


def _geometry(source: MolecularGeometry, xyz: torch.Tensor) -> MolecularGeometry:
    return MolecularGeometry.from_bohr(zip(source.symbols, xyz.tolist(), strict=True))


def nuclear_gradient(
    geometry: MolecularGeometry, energy: Energy, *, step: float = 1e-3
) -> torch.Tensor:
    """Numerically differentiate total energy in Ha/Bohr with 6N energy calls.

    The displacement is in Bohr. For a relaxed variational surface the callback
    must reoptimize the electronic parameters separately at each geometry.
    """
    xyz = torch.tensor(geometry.in_bohr(), dtype=torch.float64, device="cpu")

    def evaluate(point: torch.Tensor) -> torch.Tensor:
        return point.new_tensor(_evaluate(energy, _geometry(geometry, point)))

    grad = central_difference_gradient(evaluate, xyz, step=step).reshape_as(xyz)
    if not torch.isfinite(grad).all():
        raise ValueError("nonfinite nuclear gradient")
    return grad


@dataclass(frozen=True)
class GeometryResult:
    """Final geometry, accepted energies including the start, and termination evidence."""

    geometry: MolecularGeometry
    energies: tuple[float, ...]
    gradient: torch.Tensor
    reason: str
    evaluations: int


def optimize_geometry(
    geometry: MolecularGeometry,
    energy: Energy,
    *,
    step: float = 1e-3,
    tolerance: float = 1e-5,
    max_steps: int = 40,
    max_displacement: float = 0.2,
) -> GeometryResult:
    """Descend in Cartesian coordinates with Armijo backtracking.

    Both displacement limits and the finite difference step use Bohr. Stop
    when the largest absolute gradient component is at most tolerance in
    Ha/Bohr. Inspect reason before treating the result as stationary.
    """
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if any(not math.isfinite(v) or v <= 0 for v in (step, tolerance, max_displacement)):
        raise ValueError(
            "step, tolerance and max_displacement must be positive and finite"
        )
    evaluations = 0

    def counted(point: MolecularGeometry) -> float:
        nonlocal evaluations
        evaluations += 1
        return energy(point)

    history = [_evaluate(counted, geometry)]
    while True:
        gradient = nuclear_gradient(geometry, counted, step=step)
        largest = float(gradient.abs().max())
        if largest <= tolerance:
            reason = "gradient_tolerance"
            break
        if len(history) - 1 >= max_steps:
            reason = "max_steps"
            break
        xyz = gradient.new_tensor(geometry.in_bohr())
        scale = min(1.0, max_displacement / largest)
        norm2 = float(gradient.square().sum())
        for _ in range(16):
            trial = _geometry(geometry, xyz - scale * gradient)
            value = _evaluate(counted, trial)
            if value < history[-1] and value <= history[-1] - 1e-4 * scale * norm2:
                geometry = trial
                history.append(value)
                break
            scale *= 0.5
        else:
            reason = "line_search_failed"
            break
    return GeometryResult(geometry, tuple(history), gradient, reason, evaluations)
