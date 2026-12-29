"""Stationary state entry point sharing the direct dynamics execution contract."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from flagquantum.core.drives import DrivenHamiltonian, TimeDependent
from flagquantum.core.dynamics import DQME, Lindblad, OpenQuantumSystem
from flagquantum.core.measurement import OutputRequest
from flagquantum.core.operators.local import LocalObservable, as_local
from flagquantum.core.operators.observable import Observable
from flagquantum.errors import CapabilityError, PlanningError
from flagquantum.runtime.options import ExecutionOptions
from flagquantum.simulation.dynamics.dqme.checkpoint import HierarchyState
from flagquantum.simulation.dynamics.dqme.correlation import CorrelationResult
from flagquantum.simulation.dynamics.dqme.evolution import observe
from flagquantum.simulation.dynamics.steady import solve

from .dqme import DQMEPlan, DQMEResult, plan_model


@dataclass(frozen=True, eq=False)
class SteadyStateResult:
    """One stationary state with a complete hierarchy at reference time zero."""

    _result: DQMEResult
    method: str
    residual: float
    uniqueness_checked: bool

    @property
    def plan(self) -> DQMEPlan:
        """Bound dynamics plan starting at the stationary hierarchy."""
        return self._result.plan

    @property
    def density_matrix(self) -> torch.Tensor:
        """Physical reduced state without a time axis."""
        return self._result.density_matrices[0]

    @property
    def probabilities(self) -> torch.Tensor:
        return self._result.probabilities[0]

    def expectation(self, name: Any = None) -> torch.Tensor:
        """Query a named output or a physical observable."""
        return self._result.expectation(name)[0]

    def reduced_density_matrix(self, target: object) -> torch.Tensor:
        return self._result.reduced_density_matrix(target)[0]

    def marginal_probabilities(self, target: object) -> torch.Tensor:
        return self._result.marginal_probabilities(target)[0]

    def purity(self, target: object = None) -> torch.Tensor:
        return self._result.purity(target)[0]

    def vn_entropy(
        self, target: object = None, *, log_base: float | None = None
    ) -> torch.Tensor:
        return self._result.vn_entropy(target, log_base=log_base)[0]

    def mutual_information(
        self, left: object, right: object, *, log_base: float | None = None
    ) -> torch.Tensor:
        return self._result.mutual_information(left, right, log_base=log_base)[0]

    def diagnostics(self) -> dict[str, float]:
        """Full generator residual and physical density diagnostics."""
        return {**self._result.diagnostics(), "residual": self.residual}

    def checkpoint(self) -> HierarchyState:
        return self._result.checkpoint()

    def resume(self, *, times: Any) -> DQMEResult:
        """Evolve the stationary state on a grid starting at zero."""
        return self._result.resume(times=times)

    def correlation(
        self, a: Any, b: Any, *, delays: Any, side: str = "left"
    ) -> CorrelationResult:
        """Stationary correlation with insertion on every auxiliary block."""
        return self._result.correlation(a, b, delays=delays, side=side)


def _shape_input(system: OpenQuantumSystem) -> Any:
    """Provide a basis vector for shape binding only, independent of the solve."""
    if system.dimensions is not None:
        return dict.fromkeys(range(len(system.dimensions)), 0)
    operators = (
        system.hamiltonian,
        *system.collapse_ops,
        *(i.operator for i in system.interactions),
    )
    wires = 0
    for op in operators:
        if isinstance(op, (LocalObservable, Observable)):
            for term in as_local(op).terms:
                for factor in term.factors:
                    if type(factor.target) is int:
                        wires = max(wires, factor.target + 1)
        elif isinstance(op, torch.Tensor) and op.ndim == 2 and op.size(0) > 1:
            d = op.size(0)
            if d & (d - 1):
                raise ValueError("declare dimensions for non-qubit matrices")
            wires = max(wires, d.bit_length() - 1)
    if not wires:
        raise ValueError("declare registers or dimensions for steadystate")
    return "0" * wires


def steadystate(
    system: OpenQuantumSystem,
    *,
    solver: DQME | Lindblad | None = None,
    method: str = "auto",
    tolerance: float | None = None,
    max_iterations: int | None = None,
    restart: int | None = None,
    outputs: OutputRequest | Sequence[OutputRequest] | None = None,
    options: ExecutionOptions | None = None,
) -> SteadyStateResult:
    """Solve a static open system at unit physical trace without time stepping.

    Defaults to Lindblad without a memory bath. Explicit reservoirs require
    DQME(max_tier=...). The stationary method is auto, direct or gmres.
    The solver integrator governs subsequent correlations and continuation.
    Only the direct linear solve checks numerical uniqueness.
    """
    if not isinstance(system, OpenQuantumSystem):
        raise TypeError("steadystate requires an OpenQuantumSystem")
    if solver is None:
        if system.interactions:
            raise TypeError("supply solver=DQME(max_tier=...) for memory baths")
        solver = Lindblad()
    if isinstance(solver, DQME) and solver.max_tier in ("auto", None):
        raise CapabilityError("automatic tiers require a single time evolution")
    if isinstance(solver, DQME) and (
        solver.shard_hierarchy or solver.compression == "mps"
    ):
        raise CapabilityError("MPS and sharding require a single time evolution")
    if isinstance(solver, DQME) and solver.cuda_graph:
        raise CapabilityError("cuda_graph is for direct time evolution")
    if isinstance(solver, DQME) and solver.compression:
        raise CapabilityError(
            "steady-state linear solves require uncompressed complex blocks"
        )
    if isinstance(solver, DQME) and solver.path == "circuit":
        raise CapabilityError("steadystate requires direct evolution")
    if isinstance(system.hamiltonian, (DrivenHamiltonian, TimeDependent)):
        raise CapabilityError("steadystate requires a time-independent Hamiltonian")
    seed = _shape_input(system)
    if isinstance(options, ExecutionOptions) and options.memory_limit_bytes is not None:
        dimension = system.dimension or 2 ** len(seed)
        itemsize = 8 if options.precision == "complex64" else 16
        if dimension * dimension * itemsize > options.memory_limit_bytes:
            raise PlanningError("physical density matrix exceeds memory_limit_bytes")
    plan = plan_model(
        system,
        trajectory=False,
        initial_state=seed,
        times=[0.0],
        outputs=outputs,
        options=options,
        solver=solver,
        method=None,
        solve_tolerance=None,
    )
    budget = plan.memory_limit_bytes
    solution = solve(
        plan.problem,
        method=method,
        tolerance=tolerance,
        max_iterations=max_iterations,
        restart=restart,
        budget=None if budget is None else budget - plan.minimum_bytes,
    )
    blocks = solution.blocks
    problem = replace(plan.problem, initial=blocks[0], initial_blocks=blocks)
    physical = blocks[:1]
    snapshots = (
        (blocks,) if problem.store_hierarchy != "none" and problem.couplings else ()
    )
    result = DQMEResult(
        replace(plan, problem=problem),
        problem.times,
        physical,
        observe(problem, physical),
        None,
        _snapshots=snapshots,
    )
    return SteadyStateResult(
        result, solution.method, solution.residual, solution.uniqueness_checked
    )
