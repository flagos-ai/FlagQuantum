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
class DQME:
    """Static bosonic model with one Hermitian system coupling and a total tier.

    Supply the initial condition and time grid separately to flagquantum.plan.
    A tensor parameter can be shared across models and differentiated in run.
    """

    hamiltonian: Any
    coupling: Any
    bath: BosonicBath
    max_tier: int
    dimensions: Sequence[int] | None = None

    def __post_init__(self) -> None:
        if type(self.max_tier) is not int or self.max_tier < 1:
            raise ValueError("max_tier must be a positive integer")
        if not isinstance(self.bath, BosonicBath):
            raise TypeError("bath must be a BosonicBath")
        if self.dimensions is not None:
            object.__setattr__(self, "dimensions", tuple(self.dimensions))
