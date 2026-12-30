"""Coordinate thermal pole and hierarchy refinement for direct DQME."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from flagquantum.core.dynamics import Interaction
from flagquantum.simulation.dynamics.dqme.bath import independent_modes
from flagquantum.simulation.dynamics.integrators.adaptive import RK4Report

if TYPE_CHECKING:
    from .dqme import DQMEPlan, DQMEResult
    from .tiers import TierTrial


@dataclass(frozen=True)
class AccuracyPolicy:
    tolerance: float
    interactions: tuple[Interaction, ...]
    automatic_baths: tuple[int, ...]
    order_limit: int | None

    @property
    def output_tolerance(self) -> float:
        return self.tolerance * (0.45 if self.automatic_baths else 0.9)

    def summary(self) -> dict[str, object]:
        return dict(
            tolerance=self.tolerance,
            output_tolerance=self.output_tolerance,
            decomposition="pade" if self.automatic_baths else "supplied",
            automatic_baths=list(self.automatic_baths),
            initial_order=2 if self.automatic_baths else None,
            order_limit=self.order_limit,
        )


@dataclass(frozen=True)
class BathTrial:
    order: int
    tier: int
    modes: int
    change: float
    tiers: tuple[TierTrial, ...] = ()
    comparison_sharded: bool = False


@dataclass(frozen=True)
class AccuracyReport:
    """Separate output changes from the integrator's relative defect."""

    output_tolerance: float
    automatic_baths: tuple[int, ...]
    bath_history: tuple[BathTrial, ...]
    bath_converged: bool | None
    tier_converged: bool
    maximum_relative_defect: float | None
    solve_tolerance: float | None
    rk4: RK4Report | None

    @property
    def bath_order(self) -> int | None:
        return self.bath_history[-1].order if self.bath_history else None

    @property
    def integration_converged(self) -> bool:
        if self.rk4 is not None:
            return self.rk4.estimated_error <= self.rk4.tolerance
        assert (
            self.maximum_relative_defect is not None
            and self.solve_tolerance is not None
        )
        return self.maximum_relative_defect <= self.solve_tolerance

    @property
    def converged(self) -> bool:
        return (
            self.tier_converged
            and self.bath_converged is not False
            and self.integration_converged
        )

    def __str__(self) -> str:
        lines = (
            ["Padé order   Tier   Modes   Output change"]
            if self.bath_history
            else ["Bath expansion supplied (unchecked)"]
        )
        for entry in self.bath_history:
            lines.append(
                f"{entry.order:10d} {entry.tier:6d} {entry.modes:7d}   {entry.change:.4g}"
            )
        lines.append(f"Output change target {self.output_tolerance:g} per check")
        if self.bath_converged is False:
            lines.append("Bath expansion unresolved")
        if self.rk4 is not None:
            r = self.rk4
            lines.append(
                f"RK4 estimated error {r.estimated_error:.4g} (target {r.tolerance:g}, {r.accepted} accepted, {r.rejected} rejected)"
            )
        else:
            assert (
                self.maximum_relative_defect is not None
                and self.solve_tolerance is not None
            )
            lines.append(
                f"Krylov relative defect {self.maximum_relative_defect:.4g} (target {self.solve_tolerance:g})"
            )
        return "\n".join(lines)


def _order(plan: DQMEPlan, policy: AccuracyPolicy, order: int) -> DQMEPlan:
    from .dqme import _check_budget

    p = plan.problem
    counts, modes = independent_modes(
        policy.interactions, p.initial.dtype, p.initial.device, order=order
    )
    updated = replace(p, mode_counts=counts, coefficients=modes)
    if plan.adaptive_group:
        from .dqme import place_candidate

        return place_candidate(plan, updated, plan.adaptive_group)
    shard = None
    if plan.shard:
        from .sharded import prepare

        search = plan.tier_search
        shard = prepare(
            updated,
            plan.memory_limit_bytes,
            search.checkpointing if search else False,
            search,
        )
    return _check_budget(replace(plan, problem=updated, shard=shard))


def _values(result: DQMEResult) -> tuple[torch.Tensor, ...]:
    return tuple(v.detach() for v in result.observables.values()) or (
        result.density_matrices.detach(),
    )


def refine(plan: DQMEPlan, policy: AccuracyPolicy) -> DQMEResult:
    """Compare adjacent thermal orders at the same selected hierarchy tier."""
    from .dqme import _check_budget, run
    from .tiers import _cuda_capacity, has_live_inputs

    base = replace(plan, accuracy_policy=None)
    history: list[BathTrial] = []
    bath_ok = None
    order = 2
    previous: tuple[torch.Tensor, ...] | None = None
    last_tier = None
    comparison_sharded = False
    while True:
        trial = base if order == 2 else _order(base, policy, order)
        # A rejected thermal order needs neither gradients nor checkpoints.
        # Keep the likely last solve live as the bath change approaches target.
        probe = (
            policy.order_limit is not None
            and order < policy.order_limit
            and (not history or history[-1].change > 10 * policy.output_tolerance)
            and not trial.shard
            and not trial.problem.drives
            and has_live_inputs(trial.problem)
        )
        if probe:
            with torch.no_grad():
                result = run(
                    replace(
                        trial,
                        problem=replace(
                            trial.problem,
                            require_gradients=False,
                            store_hierarchy="none",
                        ),
                    )
                )
        else:
            result = run(trial)
        report = result.convergence
        assert report is not None
        if policy.order_limit is None:
            break
        tier = report.selected_tier
        with torch.no_grad():
            if previous is None or last_tier != tier:
                lower = replace(
                    result.plan,
                    problem=replace(
                        result.plan.problem,
                        require_gradients=False,
                        store_hierarchy="none",
                    ),
                )
                lower = _order(lower, policy, order - 1)
                comparison_sharded = lower.shard is not None
                _cuda_capacity(lower)
                previous = _values(run(lower))
            current = _values(result)
            delta = torch.stack(
                [(a - b).abs().amax() for a, b in zip(current, previous, strict=True)]
            ).amax()
            if trial.comparison_group:
                from .sharded import global_max

                delta = global_max(delta, trial.comparison_group)
            change = float(delta)
            history.append(
                BathTrial(
                    order,
                    tier,
                    sum(trial.problem.mode_counts),
                    change,
                    report.history,
                    comparison_sharded,
                )
            )
            bath_ok = change <= report.tolerance
        if bath_ok or not report.converged or order == policy.order_limit:
            if not bath_ok:
                warnings.warn(
                    f"Padé bath expansion did not converge at order {order} (change={change}, tolerance={report.tolerance})",
                    RuntimeWarning,
                    stacklevel=3,
                )
            break
        previous = tuple(v.clone() for v in current)
        comparison_sharded = result.plan.shard is not None
        last_tier = tier
        order += 1
        del result, current, trial
    if probe:
        selected = replace(
            result.plan, problem=replace(trial.problem, max_tier=report.selected_tier)
        )
        if selected.adaptive_group:
            from .dqme import place_candidate

            selected = place_candidate(
                selected, selected.problem, selected.adaptive_group
            )
        del result
        _check_budget(selected)
        _cuda_capacity(selected)
        started = time.perf_counter()
        result = run(selected)
        report = replace(report, replay_seconds=time.perf_counter() - started)
    accuracy = AccuracyReport(
        policy.output_tolerance,
        policy.automatic_baths,
        tuple(history),
        bath_ok,
        report.converged,
        result.maximum_relative_defect,
        result.plan.problem.solve_tolerance if result.rk4 is None else None,
        result.rk4,
    )
    return replace(
        result,
        convergence=replace(
            report,
            tolerance=policy.tolerance,
            accuracy=accuracy,
            converged=accuracy.converged,
        ),
    )


def mode_limits(
    counts: tuple[int, ...], statistics: tuple[bool, ...], policy: AccuracyPolicy | None
) -> tuple[int, int, int, int]:
    """Count bosonic and fermionic modes at the first comparison and the cap."""
    nf = sum(n for n, flag in zip(counts, statistics, strict=True) if flag)
    nb = sum(counts) - nf
    if policy is None or not policy.automatic_baths:
        return nb, nf, nb, nf
    leads = sum(statistics[i] for i in policy.automatic_baths)
    drude = len(policy.automatic_baths) - leads
    extra = (policy.order_limit or 8) - 2
    return nb - drude, nf - 2 * leads, nb + extra * drude, nf + extra * 2 * leads
