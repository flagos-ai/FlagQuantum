"""Physical inputs for finite-mode open quantum dynamics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class BosonicBath:
    """C(t) = sum eta[k] exp(-gamma[k] t). Complex poles occur in conjugate pairs.

    Pass one-dimensional tensors or sequences of scalar coefficients and rates.
    The caller owns the accuracy and physical validity of the decomposition.
    """

    eta: Sequence[float | complex | torch.Tensor] | torch.Tensor
    gamma: Sequence[float | complex | torch.Tensor] | torch.Tensor


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DrudeLorentzBath:
    """Physical Drude parameters in units with hbar = kB = 1."""

    reorganization_energy: float | torch.Tensor
    cutoff: float | torch.Tensor
    temperature: float | torch.Tensor


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Interaction:
    """One Hermitian system operator coupled to an independent bath."""

    operator: Any
    bath: BosonicBath | DrudeLorentzBath

    def __post_init__(self) -> None:
        if not isinstance(self.bath, (BosonicBath, DrudeLorentzBath)):
            raise TypeError("expected a BosonicBath or DrudeLorentzBath")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class OpenQuantumSystem:
    """Static system Hamiltonian and independent reservoir interactions."""

    hamiltonian: Any
    interactions: Sequence[Interaction]
    dimensions: Sequence[int] | None = None

    def __post_init__(self) -> None:
        items = tuple(self.interactions)
        if not items:
            raise ValueError("at least one interaction is required")
        if not all(isinstance(item, Interaction) for item in items):
            raise TypeError("interactions must contain Interaction objects")
        object.__setattr__(self, "interactions", items)
        if self.dimensions is not None:
            object.__setattr__(self, "dimensions", tuple(self.dimensions))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DQME:
    """Total-tier solver for an OpenQuantumSystem.

    The legacy program form supplies hamiltonian, coupling and bath together
    and selects the path with the string solver argument of flagquantum.plan.
    """

    max_tier: int
    matsubara: int | None = None
    path: str = "direct"
    hamiltonian: Any = None
    coupling: Any = None
    bath: BosonicBath | None = None
    dimensions: Sequence[int] | None = None

    def __post_init__(self) -> None:
        if type(self.max_tier) is not int or self.max_tier < 1:
            raise ValueError("max_tier must be a positive integer")
        if self.path not in ("direct", "circuit"):
            raise ValueError("path must be direct or circuit")
        if self.matsubara is not None and (
            type(self.matsubara) is not int or self.matsubara < 0
        ):
            raise ValueError("matsubara must be a nonnegative integer")
        if any(
            x is not None
            for x in (self.hamiltonian, self.coupling, self.bath, self.dimensions)
        ):
            if (
                self.hamiltonian is None
                or self.coupling is None
                or not isinstance(self.bath, BosonicBath)
            ):
                raise TypeError(
                    "legacy DQME requires hamiltonian, coupling and a BosonicBath together"
                )
            if self.path != "direct" or self.matsubara is not None:
                raise ValueError(
                    "path and matsubara require a separate OpenQuantumSystem"
                )
        if self.dimensions is not None:
            object.__setattr__(self, "dimensions", tuple(self.dimensions))
