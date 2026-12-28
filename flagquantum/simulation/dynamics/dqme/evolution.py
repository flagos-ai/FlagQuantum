"""Propagate auxiliary blocks and retain requested snapshots."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..drives import Drive, advance
from ..integrators import advance_interval
from ..problem import _error, _solve_max_iterations
from .generator import Generator, Operator


@dataclass(frozen=True)
class Problem:
    hamiltonian: Operator
    couplings: tuple[Operator, ...]
    mode_counts: tuple[int, ...]
    coefficients: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    initial: torch.Tensor
    times: torch.Tensor
    observables: dict[str, torch.Tensor]
    max_tier: int
    method: str
    solve_tolerance: float
    require_gradients: bool
    collapse: tuple[torch.Tensor, ...] = ()
    drives: tuple[Drive, ...] = ()
    initial_blocks: torch.Tensor | None = None
    store_hierarchy: str = "final"

    def generator(self) -> Generator:
        return Generator(
            self.hamiltonian,
            self.couplings,
            self.mode_counts,
            self.coefficients,
            self.max_tier,
            self.collapse,
        )

    @property
    def auxiliary_count(self) -> int:
        """Number of retained coefficients including the physical state."""
        return math.comb(len(self.coefficients[0]) + self.max_tier, self.max_tier)


def initial_blocks(problem: Problem) -> torch.Tensor:
    """Return the full continuation state or the factorized initial hierarchy."""
    if problem.initial_blocks is not None:
        return problem.initial_blocks
    rho = problem.initial
    if not problem.couplings:
        return rho.unsqueeze(0)
    return torch.cat(
        (rho[None], rho.new_zeros((problem.auxiliary_count - 1, *rho.shape)))
    )


def propagate(problem: Problem) -> tuple[torch.Tensor, float, tuple[torch.Tensor, ...]]:
    """Advance physical or operator-inserted blocks without normalization."""
    rho = problem.initial
    blocks = initial_blocks(problem)
    if not problem.couplings:
        from ..lindblad.generator import Liouvillian

        generator = Liouvillian(
            problem.hamiltonian, problem.collapse, hilbert_dimension=rho.size(-1)
        ).derivative
        state = blocks[0]
    else:
        generator = problem.generator()
        state = blocks
    keep_all = problem.store_hierarchy == "all" and bool(problem.couplings)
    snapshots = [blocks] if keep_all else []
    trajectory = [blocks[0]]
    defect = 0.0
    for index, duration in enumerate(problem.times.diff()):
        if problem.drives:
            state, residual = advance(
                generator, problem.drives, state, problem.times[index], duration
            )
        else:
            state, residual = advance_interval(
                generator,
                state,
                duration,
                method=problem.method,
                solve_tolerance=problem.solve_tolerance,
                solve_max_iterations=_solve_max_iterations(
                    math.ceil(math.sqrt(state.numel()))
                ),
            )
        if not math.isfinite(residual) or residual > problem.solve_tolerance:
            raise _error(
                "integration_not_converged",
                f"relative defect {residual} exceeds tolerance",
                "solve_tolerance",
            )
        defect = max(defect, residual)
        if keep_all:
            snapshots.append(state)
        # A view alone would retain every full hierarchy in inference mode.
        trajectory.append(state[0].clone() if problem.couplings else state)
    physical = torch.stack(trajectory)
    if not torch.isfinite(physical).all() or not torch.isfinite(state).all():
        raise _error(
            "non_finite_value", "nonfinite evolution; refine the time grid", "times"
        )
    if problem.couplings and problem.store_hierarchy == "final":
        snapshots.append(state)
    return physical, defect, tuple(snapshots)


def observe(problem: Problem, physical: torch.Tensor) -> dict[str, torch.Tensor]:
    """Use the physical vacuum trajectory for either solver."""
    if problem.require_gradients and not physical.requires_grad:
        raise _error(
            "gradients_not_available",
            "trajectory has no live gradient graph",
            "require_gradients",
        )
    outputs = {
        name: torch.einsum("...ij,ji->...", physical, matrix).real
        for name, matrix in problem.observables.items()
    }
    return outputs
