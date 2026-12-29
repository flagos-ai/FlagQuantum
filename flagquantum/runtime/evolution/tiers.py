"""Select the total hierarchy tier from successive physical trajectories."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Literal

import torch

from flagquantum.errors import PlanningError

if TYPE_CHECKING:
    from .dqme import DQMEPlan, DQMEResult


@dataclass(frozen=True)
class TierSearch:
    tolerance: float
    limit: int
    checkpointing: bool | Literal["auto"]
    start: int = 2
    step: ClassVar[int] = 2

    def for_shards(self, modes: int, world_size: int) -> TierSearch:
        """Reserve at least one block per rank and one higher comparison tier."""
        start = self.start
        while math.comb(modes + start, start) < world_size:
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


@dataclass(frozen=True)
class TierConvergence:
    """Absolute changes across all sampled times and batch elements."""

    converged: bool
    tolerance: float
    metric: str
    history: tuple[TierTrial, ...]

    @property
    def selected_tier(self) -> int:
        return self.history[-1].tier

    def __str__(self) -> str:
        status = (
            "converged" if self.converged else "tier limit reached without convergence"
        )
        lines = [f"Tier   Blocks   {self.metric} change"]
        for entry in self.history:
            change = "-" if entry.change is None else f"{entry.change:.4g}"
            lines.append(f"{entry.tier:4d} {entry.blocks:8d}   {change}")
        lines.append(
            f"{status} at tier {self.selected_tier} (tolerance={self.tolerance:g})"
        )
        return "\n".join(lines)


def search(plan: DQMEPlan, policy: TierSearch) -> DQMEResult:
    """Reuse normalized inputs, retaining only detached comparison data."""
    from .dqme import _check_budget, run

    history = []
    previous: tuple[torch.Tensor, ...] | None = None
    trial = replace(plan, tier_search=None)
    while True:
        result = run(trial)
        tier = trial.problem.max_tier
        metric = "Observable" if result.observables else "Density matrix"
        values = tuple(result.observables.values()) or (result.density_matrices,)
        current = tuple(v.detach() for v in values)
        change = None
        if previous is not None:
            delta = torch.stack(
                [(v - u).abs().amax() for v, u in zip(current, previous, strict=True)]
            ).amax()
            if trial.shard:
                import torch.distributed as dist

                # All ranks must take the same branch, even for different readouts.
                delta = torch.nan_to_num(delta, nan=math.inf, posinf=math.inf)
                dist.all_reduce(
                    delta, op=dist.ReduceOp.MAX, group=trial.shard.context.process_group
                )
            change = float(delta)
            if not math.isfinite(change):
                raise FloatingPointError(f"non-finite trajectory change at tier {tier}")
        history.append(
            TierTrial(tier, trial.auxiliary_count, change, trial.minimum_bytes)
        )
        converged = change is not None and change <= policy.tolerance
        if converged or tier == policy.limit:
            report = TierConvergence(
                converged, policy.tolerance, metric, tuple(history)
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
        problem = replace(plan.problem, max_tier=min(tier + policy.step, policy.limit))
        shard = None
        if plan.shard:
            from .sharded import prepare

            shard = prepare(problem, plan.memory_limit_bytes, policy.checkpointing)
        trial = _check_budget(replace(trial, problem=problem, shard=shard))
