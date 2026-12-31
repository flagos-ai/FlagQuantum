"""Bind physical parameter points and run vectorized chunks on one device."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from flagquantum.core.dynamics import DQME, Lindblad, OpenQuantumSystem
from flagquantum.core.measurement import OutputRequest
from flagquantum.errors import CapabilityError, PlanningError
from flagquantum.runtime.options import ExecutionOptions
from flagquantum.simulation.dynamics.dqme.checkpoint import HierarchyState
from flagquantum.simulation.dynamics.dqme.evolution import observe
from flagquantum.simulation.dynamics.dqme.sweep import batch

from .dqme import DQMEPlan, DQMEResult, plan_model


@dataclass(frozen=True, eq=False)
class SweepResult:
    """Ordered trajectories. Stacked axes are time, parameter point and optional batch."""

    values: tuple[Any, ...]
    results: tuple[DQMEResult, ...]
    chunk_sizes: tuple[int, ...]

    @property
    def times(self) -> torch.Tensor:
        return self.results[0].times

    @property
    def density_matrices(self) -> torch.Tensor:
        return torch.stack([r.density_matrices for r in self.results], dim=1)

    @property
    def probabilities(self) -> torch.Tensor:
        return torch.stack([r.probabilities for r in self.results], dim=1)

    def expectation(self, name: Any = None) -> torch.Tensor:
        """Stack a named measurement or a shared physical operator."""
        return torch.stack([r.expectation(name) for r in self.results], dim=1)


def sweep(
    build_system: Callable[[Any], OpenQuantumSystem],
    values: Iterable[Any],
    *,
    solver: DQME | Lindblad,
    initial_state: Any,
    times: Any,
    chunk_size: int | None = None,
    outputs: OutputRequest | Sequence[OutputRequest] | None = None,
    options: ExecutionOptions | None = None,
) -> SweepResult:
    """Map a factory over values and batch static direct RK4 models by chunk.

    Pass live scalar tensors or parameter records. Keep register order, mode
    counts and collapse channel counts fixed. The same initial state and grid
    apply to all points. Chunking bounds active propagation workspace, while
    trajectories, retained snapshots and live graphs remain in the result.
    """
    if isinstance(solver, DQME) and solver.max_tier in ("auto", None):
        raise CapabilityError("automatic tiers require a single time evolution")
    if isinstance(solver, DQME) and (
        solver.shard_hierarchy or solver.compression == "mps"
    ):
        raise CapabilityError("MPS and sharding require a single time evolution")
    if isinstance(solver, DQME) and solver.cuda_graph:
        raise CapabilityError("sweep uses vectorized execution without cuda_graph")
    if not callable(build_system):
        raise TypeError("build_system must be callable")
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size < 1):
        raise ValueError("chunk_size must be a positive integer")
    if isinstance(initial_state, HierarchyState):
        raise CapabilityError("sweep requires a shared factorized initial state")
    points = tuple(values)
    if not points:
        raise ValueError("sweep requires at least one parameter point")
    results = []
    sizes = []
    pending: list[DQMEPlan] = []
    signature = None
    retained = 0

    def flush() -> None:
        states, history = batch([p.problem for p in pending])
        for i, plan in enumerate(pending):
            p = plan.problem
            results.append(
                DQMEResult(
                    plan,
                    p.times,
                    states[i],
                    observe(p, states[i]),
                    0.0,
                    _snapshots=tuple(h[i] for h in history),
                )
            )
        sizes.append(len(pending))
        pending.clear()

    active = 0
    for point in points:
        system = build_system(point)
        if not isinstance(system, OpenQuantumSystem):
            raise TypeError("build_system must return OpenQuantumSystem")
        plan = plan_model(
            system,
            trajectory=False,
            solver=solver,
            initial_state=initial_state,
            times=times,
            options=options,
            outputs=outputs,
            method=None,
            solve_tolerance=None,
        )
        p = plan.problem
        if plan.solver != "direct" or p.method != "runge-kutta" or p.drives:
            raise CapabilityError("sweep requires static direct runge-kutta evolution")
        current = (
            plan.layout.dimensions,
            plan.layout.labels,
            p.mode_counts,
            p.fermionic,
            len(p.collapse),
            p.initial.shape,
        )
        if signature is not None and signature != current:
            raise ValueError(
                "sweep points require matching registers, modes and collapse counts"
            )
        signature = current
        limit = plan.memory_limit_bytes
        output = p.initial.numel() * p.initial.element_size() * p.times.numel()
        if (
            pending
            and limit is not None
            and retained + active + plan.minimum_bytes + output > limit
        ):
            flush()
            active = 0
        if limit is not None and retained + plan.minimum_bytes + output > limit:
            raise PlanningError(
                "sweep trajectories and state exceed memory_limit_bytes"
            )
        pending.append(plan)
        saved = plan.history_bytes + (
            plan.state_bytes if p.store_hierarchy != "none" else 0
        )
        retained += output + saved
        active += plan.minimum_bytes - saved
        if len(pending) == chunk_size:
            flush()
            active = 0
    if pending:
        flush()
    return SweepResult(points, tuple(results), tuple(sizes))
