"""Select the total hierarchy tier from successive physical trajectories."""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Literal

import torch

from flagquantum.errors import PlanningError
from flagquantum.simulation.dynamics.dqme.graded import block_count

if TYPE_CHECKING:
    from flagquantum.simulation.dynamics.dqme.evolution import Problem

    from .accuracy import AccuracyReport
    from .dqme import DQMEPlan, DQMEResult


def has_live_inputs(p: Problem) -> bool:
    return torch.is_grad_enabled() and any(
        isinstance(v, torch.Tensor) and v.requires_grad
        for v in (p.initial, *p.coefficients, p.hamiltonian, *p.couplings, *p.collapse)
    )


@dataclass(frozen=True)
class TierSearch:
    tolerance: float
    limit: int
    checkpointing: bool | Literal["auto"]
    start: int = 2
    thermal_policy: tuple[int | None, tuple[int, ...]] | None = None
    step: ClassVar[int] = 2

    def for_shards(self, modes: int, world_size: int, fermions: int = 0) -> TierSearch:
        """Reserve at least one block per rank and one higher comparison tier."""
        if not modes and fermions < (world_size - 1).bit_length():
            raise PlanningError(
                f"binary hierarchy capacity is {1 << fermions} blocks for {world_size} ranks. Use fewer ranks"
            )
        start = self.start
        while block_count(modes, fermions, start) < world_size:
            start += 1
            if start >= self.limit:
                raise PlanningError(
                    "increase tier_limit or use fewer ranks to compare two tiers"
                )
        return replace(self, start=start)

    def summary(self) -> dict[str, object]:
        return dict(
            initial_tier=self.start,
            step=self.step,
            max_step=4,
            tier_limit=self.limit,
            tolerance=self.tolerance,
            estimates_for="initial_tier",
        )


@dataclass(frozen=True)
class TierTrial:
    tier: int
    blocks: int
    change: float | None
    minimum_bytes: int
    elapsed_seconds: float
    trace_error: float
    available_cuda_bytes: int | None
    gradient_free_probe: bool
    sharded: bool = False
    selection_reason: str | None = None
    active_ranks: int = 1


@dataclass(frozen=True)
class TierConvergence:
    """Absolute changes across all sampled times and batch elements."""

    converged: bool
    tolerance: float
    metric: str
    history: tuple[TierTrial, ...]
    replay_seconds: float | None
    accuracy: AccuracyReport | None = None

    @property
    def selected_tier(self) -> int:
        return self.history[-1].tier

    def __str__(self) -> str:
        if self.accuracy is not None:
            status = "converged" if self.converged else "accuracy target unresolved"
        else:
            status = (
                "converged"
                if self.converged
                else "tier limit reached without convergence"
            )
        lines = [f"Tier   Blocks   {self.metric} change"]
        for entry in self.history:
            change = "-" if entry.change is None else f"{entry.change:.4g}"
            lines.append(f"{entry.tier:4d} {entry.blocks:8d}   {change}")
        lines.append(
            f"{status} at tier {self.selected_tier} (tolerance={self.tolerance:g})"
        )
        if self.accuracy is not None:
            lines.append(str(self.accuracy))
        return "\n".join(lines)


def _next_tier(
    policy: TierSearch, history: list[TierTrial], modes: int, fermions: int = 0
) -> int:
    """Skip one intermediate tier only for slow, far-from-target decay."""
    tier = history[-1].tier
    step = policy.step
    if len(history) >= 3 and tier + 4 < policy.limit:
        last, prior = history[-1].change, history[-2].change
        assert last is not None and prior is not None
        if (
            last > 1e4 * policy.tolerance
            and prior >= last >= prior / 10
            and block_count(modes - fermions, fermions, tier + 4)
            <= 2 * block_count(modes - fermions, fermions, tier + 2)
        ):
            step = 4
    return min(tier + step, policy.limit)


def _cuda_capacity(trial: DQMEPlan) -> int | None:
    device = trial.problem.initial.device
    if device.type != "cuda":
        return None
    # Release stale device indices before estimating available memory.
    workspace = trial.problem.workspace
    if (
        workspace
        and workspace.key
        and workspace.key[:2] != (trial.problem.mode_counts, trial.problem.max_tier)
    ):
        workspace.clear_topology()
    from flagquantum.compute.local import get_platform_runtime

    memory = get_platform_runtime(device.type).memory_snapshot(device)
    available = memory.free_bytes
    if (
        available is not None
        and memory.reserved_bytes is not None
        and memory.allocated_bytes is not None
    ):
        available += max(0, memory.reserved_bytes - memory.allocated_bytes)
    fits = available is None or trial.minimum_bytes <= available
    if trial.comparison_group:
        import torch.distributed as dist

        ok = torch.tensor(int(fits), device=device)
        dist.all_reduce(
            ok, op=dist.ReduceOp.MIN, group=trial.comparison_group.process_group
        )
        fits = bool(ok.item())
    if not fits:
        raise PlanningError(
            f"tier {trial.problem.max_tier} exceeds available CUDA memory on at least one device"
        )
    return available


def search(plan: DQMEPlan, policy: TierSearch) -> DQMEResult:
    """Reuse normalized inputs, retaining only detached comparison data."""
    from .dqme import _check_budget, run

    history: list[TierTrial] = []
    previous: tuple[torch.Tensor, ...] | None = None
    trial = replace(plan, tier_search=None)
    while True:
        tier = trial.problem.max_tier
        available = _cuda_capacity(trial)
        started = time.perf_counter()
        # A drive may close over trainable tensors or have side effects.
        # Near the target, retain the likely final graph to avoid another solve.
        last = history[-1].change if history else None
        probe = (
            tier < policy.limit
            and (last is None or last > 10 * policy.tolerance)
            and not trial.problem.drives
            and has_live_inputs(trial.problem)
        )
        if probe:
            with torch.no_grad():
                result = run(
                    replace(
                        trial,
                        shard=(
                            replace(trial.shard, probing=True) if trial.shard else None
                        ),
                        problem=replace(
                            trial.problem,
                            require_gradients=False,
                            store_hierarchy="none",
                        ),
                    )
                )
        else:
            result = run(trial)
        trace = result.density_matrices.detach().diagonal(dim1=-2, dim2=-1).sum(-1)
        trace_error = float((trace - 1).abs().amax())
        metric = "Observable" if result.observables else "Density matrix"
        values = tuple(result.observables.values()) or (result.density_matrices,)
        current = tuple(v.detach() for v in values)
        change = None
        if previous is not None:
            delta = torch.stack(
                [(v - u).abs().amax() for v, u in zip(current, previous, strict=True)]
            ).amax()
            if trial.comparison_group:
                from .sharded import global_max

                delta = global_max(delta, trial.comparison_group)
            change = float(delta)
            if not math.isfinite(change):
                raise FloatingPointError(f"non-finite trajectory change at tier {tier}")
        history.append(
            TierTrial(
                tier,
                trial.auxiliary_count,
                change,
                trial.minimum_bytes,
                time.perf_counter() - started,
                trace_error,
                available,
                probe,
                trial.shard is not None,
                trial.selection_reason,
                trial.shard.workers if trial.shard else 1,
            )
        )
        # Pauli exclusion closes a purely fermionic hierarchy exactly.
        complete = (
            bool(trial.problem.fermionic)
            and all(trial.problem.fermionic)
            and tier >= trial.problem.fermion_modes
        )
        converged = complete or (change is not None and change <= policy.tolerance)
        if converged or tier == policy.limit:
            replay_seconds = None
            if probe:
                del current, values, result, previous
                started = time.perf_counter()
                result = run(trial)
                replay_seconds = time.perf_counter() - started
            report = TierConvergence(
                converged, policy.tolerance, metric, tuple(history), replay_seconds
            )
            if not converged:
                warnings.warn(
                    f"DQME did not converge by tier_limit={tier} (change={change}, tolerance={policy.tolerance})",
                    RuntimeWarning,
                    stacklevel=3,
                )
            return replace(result, convergence=report)
        previous = tuple(v.clone() for v in current)
        del current, values, result
        problem = replace(
            plan.problem,
            max_tier=_next_tier(
                policy,
                history,
                len(plan.problem.coefficients[0]),
                plan.problem.fermion_modes,
            ),
        )
        if plan.adaptive_group:
            from .dqme import place_candidate

            trial = place_candidate(trial, problem, plan.adaptive_group)
            continue
        shard = None
        if plan.shard:
            from .sharded import prepare

            shard = prepare(problem, plan.memory_limit_bytes, policy.checkpointing)
        trial = _check_budget(replace(trial, problem=problem, shard=shard))
