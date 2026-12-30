"""Physical inputs for finite-mode open quantum dynamics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from flagquantum.core._register import Register, RegisterLayout, register_layout
from flagquantum.core.ir.state_space import ProductStateSpace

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


@dataclass(frozen=True, kw_only=True, eq=False)
class FermionicBath:
    """Paired exponential correlations of a fermionic exchange reservoir.

    Plus describes <F†(t) F(0)> and minus describes <F(t) F†(0)>.
    Each term is eta * exp(-gamma * t). Opposite poles are conjugates.
    Pass the system annihilation operator as the interaction operator.
    """

    eta_plus: Sequence[float | complex | torch.Tensor] | torch.Tensor
    eta_minus: Sequence[float | complex | torch.Tensor] | torch.Tensor
    gamma_plus: Sequence[float | complex | torch.Tensor] | torch.Tensor
    gamma_minus: Sequence[float | complex | torch.Tensor] | torch.Tensor


@dataclass(frozen=True, kw_only=True, eq=False)
class LorentzianParameters:
    """Fermionic hybridization with a Lorentzian line shape."""

    coupling: float | torch.Tensor
    bandwidth: float | torch.Tensor
    temperature: float | torch.Tensor
    chemical_potential: float | torch.Tensor = 0.0
    center: float | torch.Tensor | None = None


@dataclass(frozen=True, kw_only=True, eq=False)
class DrudeParameters:
    """Physical Drude-Lorentz input before selection of thermal poles."""

    reorganization_energy: float | torch.Tensor
    cutoff: float | torch.Tensor
    temperature: float | torch.Tensor


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Interaction:
    """One independent bath with a Hermitian coupling or fermion annihilator."""

    operator: Any
    bath: BosonicBath | FermionicBath | DrudeParameters | LorentzianParameters

    def __post_init__(self) -> None:
        if not isinstance(
            self.bath,
            (BosonicBath, FermionicBath, DrudeParameters, LorentzianParameters),
        ):
            raise TypeError(
                "expected BosonicBath, FermionicBath, LorentzianBath or DrudeLorentzBath. Call bath.decompose(...) for sampled data"
            )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False, init=False)
class OpenQuantumSystem:
    """Hamiltonian, Markovian collapse amplitudes and independent memory baths."""

    hamiltonian: Any
    interactions: Sequence[Interaction]
    collapse_ops: tuple[Any, ...]
    registers: tuple[Register, ...] | None = None
    dimensions: Sequence[int] | None = None

    def __init__(
        self,
        *,
        registers: Sequence[Register] | None = None,
        hamiltonian: Any,
        collapse_ops: Sequence[Any] = (),
        coupling: Any = None,
        bath: (
            BosonicBath | FermionicBath | DrudeParameters | LorentzianParameters | None
        ) = None,
        interactions: Sequence[Interaction] | None = None,
        dimensions: Sequence[int] | None = None,
    ) -> None:
        """Use coupling and bath together, or interactions for independent baths."""
        if registers is not None:
            if not isinstance(registers, (tuple, list)) or not registers:
                raise ValueError("registers must be a nonempty ordered list or tuple")
            registers = tuple(registers)
            dims, _ = register_layout(registers)
            if dimensions is not None and tuple(dimensions) != dims:
                raise ValueError("dimensions conflict with register order")
            dimensions = dims
        object.__setattr__(self, "registers", registers)
        if not isinstance(collapse_ops, (list, tuple)):
            raise TypeError(
                "collapse_ops must be a list or tuple of collapse amplitudes"
            )
        object.__setattr__(self, "collapse_ops", tuple(collapse_ops))
        items: tuple[Interaction, ...]
        if interactions is None and coupling is None and bath is None:
            items = ()
        elif interactions is not None:
            if coupling is not None or bath is not None:
                raise TypeError(
                    "choose either interactions or the coupling and bath pair"
                )
            items = tuple(interactions)
        else:
            if coupling is None or bath is None:
                raise TypeError(
                    "provide coupling and bath together, or supply interactions"
                )
            items = (Interaction(operator=coupling, bath=bath),)
        if interactions is not None and not items and not collapse_ops:
            raise ValueError("at least one interaction is required")
        if not all(isinstance(item, Interaction) for item in items):
            raise TypeError("interactions must contain Interaction objects")
        object.__setattr__(self, "hamiltonian", hamiltonian)
        object.__setattr__(self, "interactions", items)
        object.__setattr__(
            self, "dimensions", None if dimensions is None else tuple(dimensions)
        )

    @property
    def dimension(self) -> int | None:
        return (
            None
            if self.dimensions is None
            else ProductStateSpace(self.dimensions).dimension
        )

    def summary(self) -> str:
        if self.dimensions is None:
            order = "inferred from initial state"
        else:
            layout = RegisterLayout(self.registers or (), tuple(self.dimensions))
            order = " ⊗ ".join(layout.labels)
        supplied = [
            i.bath
            for i in self.interactions
            if isinstance(i.bath, (BosonicBath, FermionicBath))
        ]
        modes = (
            str(
                sum(
                    (
                        len(b.gamma)
                        if isinstance(b, BosonicBath)
                        else len(b.gamma_plus) + len(b.gamma_minus)
                    )
                    for b in supplied
                )
            )
            if len(supplied) == len(self.interactions)
            else "determined at execution"
        )
        return (
            f"OpenQuantumSystem\n  Tensor order (most significant first): {order}"
            f"\n  Dimensions: {self.dimensions}   Total dimension: {self.dimension}"
            f"\n  Collapse operators: {len(self.collapse_ops)}"
            f"\n  Interactions: {len(self.interactions)}   Bath modes: {modes}"
        )

    def __str__(self) -> str:
        return self.summary()


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DQME:
    """Total-tier solver for an OpenQuantumSystem.

    DQME(tolerance=...) coordinates thermal expansion, hierarchy depth and
    integration accuracy. Static Hamiltonians default to Krylov exponential
    propagation. Drives, Hermitian packing and hierarchy sharding select
    adaptive RK4. Set integrator="runge-kutta"
    to request adaptive RK4 explicitly. order_limit bounds the adaptive
    Padé expansion of unprepared Drude-Lorentz baths.

    For direct evolution, max_tier="auto" compares successive trajectories
    using an absolute tolerance (default 1e-6) up to tier_limit (default 16).
    Inspect result.convergence before using a limit-capped result.

    The legacy program form supplies hamiltonian, coupling and bath together
    and selects the path with the string solver argument of flagquantum.plan.
    """

    max_tier: int | Literal["auto"] | None = None
    path: str = "direct"
    store_hierarchy: str | None = None
    compression: str | None = None
    max_bond: int | None = None
    cutoff: float | None = None
    shard_hierarchy: bool = False
    gradient_checkpointing: bool | Literal["auto"] = False
    cuda_graph: bool = False
    integrator: str | None = None
    solve_tolerance: float | None = None
    hamiltonian: Any = None
    coupling: Any = None
    bath: BosonicBath | None = None
    dimensions: Sequence[int] | None = None

    tolerance: float | None = None
    tier_limit: int | None = None
    order_limit: int | None = None

    def __post_init__(self) -> None:
        if self.max_tier is None and self.tolerance is None:
            raise TypeError("supply max_tier or a positive tolerance")
        if self.order_limit is not None and (
            self.max_tier is not None
            or type(self.order_limit) is not int
            or self.order_limit < 2
        ):
            raise ValueError(
                "order_limit requires DQME(tolerance=...) and an integer >= 2"
            )
        if self.max_tier is None or self.max_tier == "auto":
            if self.path != "direct":
                raise ValueError("automatic tiers require direct DQME")
            if self.tolerance is not None and (
                isinstance(self.tolerance, bool)
                or not isinstance(self.tolerance, (float, int))
                or not math.isfinite(self.tolerance)
                or self.tolerance <= 0
            ):
                raise ValueError("tolerance must be positive and finite")
            if self.tier_limit is not None and (
                type(self.tier_limit) is not int or self.tier_limit < 3
            ):
                raise ValueError("tier_limit must be an integer >= 3")
        elif type(self.max_tier) is not int or self.max_tier < 1:
            raise ValueError("max_tier must be a positive integer or 'auto'")
        elif self.tolerance is not None or self.tier_limit is not None:
            raise ValueError("tolerance and tier_limit require max_tier='auto'")
        if type(self.cuda_graph) is not bool:
            raise TypeError("cuda_graph must be boolean")
        if self.cuda_graph and self.path != "direct":
            raise ValueError("cuda_graph requires direct DQME")
        if type(self.shard_hierarchy) is not bool:
            raise TypeError("shard_hierarchy must be boolean")
        if type(self.gradient_checkpointing) is not bool and not (
            isinstance(self.gradient_checkpointing, str)
            and self.gradient_checkpointing == "auto"
        ):
            raise TypeError("gradient_checkpointing must be boolean or 'auto'")
        if self.gradient_checkpointing and (
            not self.shard_hierarchy or self.cuda_graph
        ):
            raise ValueError("gradient_checkpointing requires eager hierarchy sharding")
        if self.compression == "mps" or self.shard_hierarchy:
            if (
                self.path != "direct"
                or (self.cuda_graph and self.compression == "mps")
                or self.store_hierarchy not in (None, "none")
            ):
                raise ValueError(
                    "MPS and sharding require direct execution without hierarchy retention. MPS does not support CUDA graphs"
                )
        if self.shard_hierarchy and self.compression:
            raise ValueError("sharding and compression are separate representations")
        if self.compression != "mps" and (
            self.max_bond is not None or self.cutoff is not None
        ):
            raise ValueError("max_bond and cutoff require compression='mps'")
        if self.max_bond is not None and (
            type(self.max_bond) is not int or self.max_bond < 1
        ):
            raise ValueError("max_bond must be a positive integer")
        if self.cutoff is not None and (
            type(self.cutoff) not in (float, int)
            or not math.isfinite(self.cutoff)
            or self.cutoff < 0
        ):
            raise ValueError("cutoff must be finite and nonnegative")
        if self.compression not in (None, "hermitian", "mps"):
            raise ValueError("compression must be None, hermitian or mps")
        if self.compression and self.path != "direct":
            raise ValueError("Hermitian compression requires direct DQME")
        if self.store_hierarchy not in (None, "none", "final", "all"):
            raise ValueError("store_hierarchy must be none, final or all")
        if self.path == "circuit" and self.store_hierarchy not in (None, "none"):
            raise ValueError("store_hierarchy requires direct DQME")
        if self.path not in ("direct", "circuit"):
            raise ValueError("path must be direct or circuit")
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
            if self.path != "direct":
                raise ValueError("path requires a separate OpenQuantumSystem")
        if self.dimensions is not None:
            object.__setattr__(self, "dimensions", tuple(self.dimensions))


@dataclass(frozen=True, slots=True, kw_only=True)
class Lindblad:
    """Direct density-matrix solver for systems without memory baths."""

    integrator: str | None = None
    solve_tolerance: float | None = None
