"""Single-device bosonic dissipaton workflow."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from flagquantum.core.dynamics import DQME, BosonicBath
from flagquantum.core.measurement import OutputRequest
from flagquantum.errors import CapabilityError, PlanningError
from flagquantum.runtime.options import ExecutionOptions
from flagquantum.simulation.dynamics.dqme.bath import coefficients, drude_lorentz
from flagquantum.simulation.dynamics.dqme.evolution import Problem, evolve
from flagquantum.simulation.dynamics.dqme.generator import Operator
from flagquantum.simulation.dynamics.integrators import (
    DEFAULT_INTEGRATOR,
    INTEGRATOR_NAMES,
)
from flagquantum.simulation.dynamics.problem import (
    _normalize_hamiltonian,
    _normalize_initial_state,
    _normalize_observables,
    _normalize_times,
    _resolve_batch_size,
    _resolve_state_space,
    _solve_tolerance,
)

from . import _execution_settings, _infer_n_qubits, _observables

__all__ = ("BosonicBath", "drude_lorentz", "plan", "run", "DQMEPlan", "DQMEResult")


@dataclass(frozen=True)
class DQMEPlan:
    """In-process tensor plan. Rebuild after updating trainable parameters."""

    problem: Problem
    memory_limit_bytes: int | None = None

    @property
    def edge_count(self) -> int:
        """Each mode has one incoming edge for each block below the top tier."""
        k = len(self.problem.coefficients[0])
        tier = self.problem.max_tier
        return k * math.comb(k + tier - 1, tier - 1)

    @property
    def minimum_bytes(self) -> int:
        """One state, damping vector, edge indices and three complex edge weights."""
        size = self.problem.initial.element_size()
        return (
            self.state_bytes
            + size * self.auxiliary_count
            + self.edge_count * (16 + 3 * size)
        )

    @property
    def auxiliary_count(self) -> int:
        return self.problem.auxiliary_count

    @property
    def state_bytes(self) -> int:
        """Storage of one hierarchy, excluding solver workspaces and gradients."""
        rho = self.problem.initial
        return self.auxiliary_count * rho.numel() * rho.element_size()

    def to_dict(self) -> dict[str, object]:
        """Report execution properties without serializing the live graph."""
        p = self.problem
        return dict(
            execution_path="single_device_fast_path",
            distributed=False,
            representation="density_matrix_hierarchy",
            integrator=p.method,
            method=p.method,
            device=str(p.initial.device),
            precision=str(p.initial.dtype),
            modes=len(p.coefficients[0]),
            max_tier=p.max_tier,
            auxiliary_count=self.auxiliary_count,
            batch_size=p.initial.numel() // p.initial.size(-1) ** 2,
            state_bytes=self.state_bytes,
            edge_count=self.edge_count,
            minimum_bytes=self.minimum_bytes,
            memory_limit_bytes=self.memory_limit_bytes,
            solve_tolerance=p.solve_tolerance,
            require_gradients=p.require_gradients,
            truncation="total_tier",
            approximate=True,
        )


@dataclass(frozen=True)
class DQMEResult:
    """Physical trajectory with time first and an optional second batch axis."""

    plan: DQMEPlan
    times: torch.Tensor
    density_matrices: torch.Tensor
    observables: dict[str, torch.Tensor]
    maximum_relative_defect: float

    @property
    def probabilities(self) -> torch.Tensor:
        return self.density_matrices.diagonal(dim1=-2, dim2=-1).real

    def expectation(self, name: str | None = None) -> torch.Tensor:
        """Select one requested observable by name."""
        if name is None:
            if len(self.observables) != 1:
                raise ValueError("select an observable by name")
            return next(iter(self.observables.values()))
        return self.observables[name]

    def diagnostics(self) -> dict[str, float]:
        """Inspect physical errors without clipping negative eigenvalues."""
        rho = self.density_matrices.detach()
        return dict(
            maximum_trace_drift=(rho.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)
            .abs()
            .max()
            .item(),
            maximum_hermiticity_error=(rho - rho.mH).abs().max().item(),
            minimum_eigenvalue=torch.linalg.eigvalsh((rho + rho.mH) / 2).min().item(),
        )


def plan(
    hamiltonian: Any,
    initial_state: Any,
    times: Any,
    *,
    coupling: Any,
    bath: BosonicBath,
    max_tier: int,
    outputs: OutputRequest | Sequence[OutputRequest] | None = None,
    dimensions: Sequence[int] | None = None,
    method: str = DEFAULT_INTEGRATOR,
    solve_tolerance: float | None = None,
    options: ExecutionOptions | None = None,
) -> DQMEPlan:
    """Prepare a factorized initial state and a finite total-tier hierarchy.

    Examples:
        >>> import flagquantum as fq
        >>> from flagquantum.runtime.evolution import dqme
        >>> bath = dqme.BosonicBath([0.1], [1.0])
        >>> p = dqme.plan(fq.X(0), "0", [0., .01], coupling=fq.Z(0), bath=bath, max_tier=3)
        >>> dqme.run(p).probabilities.shape
        torch.Size([2, 2])
    """
    return plan_model(
        DQME(
            hamiltonian=hamiltonian,
            coupling=coupling,
            bath=bath,
            max_tier=max_tier,
            dimensions=dimensions,
        ),
        initial_state=initial_state,
        times=times,
        outputs=outputs,
        options=options,
        method=method,
        solve_tolerance=solve_tolerance,
    )


def plan_model(
    model: DQME,
    *,
    initial_state: Any,
    times: Any,
    outputs: OutputRequest | Sequence[OutputRequest] | None,
    options: ExecutionOptions | None,
    method: str | None,
    solve_tolerance: float | None,
) -> DQMEPlan:
    """Validate and bind one model to a physical trajectory."""
    if initial_state is None or times is None:
        raise TypeError("DQME planning requires initial_state and times")
    dimensions = model.dimensions
    method = DEFAULT_INTEGRATOR if method is None else method
    if method not in INTEGRATOR_NAMES:
        raise ValueError(f"unsupported method {method!r}")
    budget = None
    if options is not None:
        if not isinstance(options, ExecutionOptions):
            raise TypeError("expected fq.ExecutionOptions")
        if options.allow_approximate is False:
            raise CapabilityError("DQME requires a finite hierarchy truncation")
        if options.method not in (None, "auto", "density_matrix"):
            raise CapabilityError(
                f"DQME does not support method={options.method!r}. "
                "Use the density_matrix hierarchy or auto."
            )
        budget = options.memory_limit_bytes
        options = replace(
            options,
            method="density_matrix",
            allow_approximate=None,
            memory_limit_bytes=None,
        )
    target, dtype, batch, grad = _execution_settings(options)
    device = torch.device(target)
    space = _resolve_state_space(
        _infer_n_qubits(initial_state) if dimensions is None else None, dimensions
    )
    tol = 1e-5 if dtype == torch.complex64 else 1e-10
    real = torch.float32 if dtype == torch.complex64 else torch.float64
    grid = _normalize_times(
        times, device=device, real_dtype=real, allow_gradients=False
    )
    rho = _normalize_initial_state(
        initial_state,
        dim=space.dimension,
        dtype=dtype,
        device=device,
        tolerance=tol,
        qubit_space=space.is_qubit_space,
    )
    _resolve_batch_size(batch, 1 if rho.ndim == 2 else rho.shape[0])

    def operator(value: Any) -> Operator:
        return _normalize_hamiltonian(
            value,
            n_wires=len(space.dimensions),
            dim=space.dimension,
            dtype=dtype,
            device=rho.device,
            tolerance=tol,
            qubit_space=space.is_qubit_space,
            dimensions=dimensions,
        )

    measured = _normalize_observables(
        _observables(outputs),
        dim=space.dimension,
        dtype=dtype,
        device=rho.device,
        qubit_space=space.is_qubit_space,
        dimensions=dimensions,
    )
    problem = Problem(
        operator(model.hamiltonian),
        operator(model.coupling),
        coefficients(model.bath, dtype, rho.device),
        rho,
        grid,
        measured,
        model.max_tier,
        method,
        _solve_tolerance(solve_tolerance, dtype=dtype, method=method),
        grad,
    )
    prepared = DQMEPlan(problem, budget)
    if budget is not None and prepared.minimum_bytes > budget:
        raise PlanningError(
            f"DQME hierarchy needs at least {prepared.minimum_bytes} bytes, "
            f"exceeding memory_limit_bytes={budget} before solver workspace"
        )
    return prepared


def run(plan: DQMEPlan) -> DQMEResult:
    """Execute a prepared hierarchy on the requested device."""
    if not isinstance(plan, DQMEPlan):
        raise TypeError("expected a DQMEPlan")
    states, outputs, defect = evolve(plan.problem)
    return DQMEResult(plan, plan.problem.times, states, outputs, defect)
