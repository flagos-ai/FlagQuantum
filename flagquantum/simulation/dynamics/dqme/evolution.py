"""Propagate auxiliary blocks and retain requested snapshots."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from ..drives import Drive, advance, stage_derivative
from ..integrators import advance_interval
from ..integrators.adaptive import RK4Interval, adaptive_interval
from ..problem import _error, _solve_max_iterations
from .generator import Generator, Operator, SearchWorkspace
from .graded import block_count, edge_count
from .packing import HermitianPacking
from .parity import ParityAction, ParityLayout, pack_operator, unpack_blocks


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
    compression: str | None = None
    rk_tolerance: float | None = None

    fermionic: tuple[bool, ...] = ()
    workspace: SearchWorkspace | None = field(default=None, compare=False, repr=False)

    def generator(self, *, local_kernel: str | None = None) -> Generator:
        domain = None
        if local_kernel is not None and not self.fermionic:
            from .shard import direct_domain

            if self.workspace:
                self.workspace.select(self.mode_counts, self.max_tier)
                if self.workspace.domain is None:
                    self.workspace.domain = direct_domain(self)
                domain = self.workspace.domain
            else:
                domain = direct_domain(self)
        generator = Generator(
            self.hamiltonian,
            self.couplings,
            self.mode_counts,
            self.coefficients,
            self.max_tier,
            self.collapse,
            domain,
            self.workspace,
            self.fermionic,
        )
        if self.fermionic and local_kernel == "triton_csr":
            generator.graded = [
                x.fuse(self.auxiliary_count, self.initial) for x in generator.graded
            ]
        if domain is not None or (self.fermionic and local_kernel == "triton_csr"):
            generator.prepare_local(
                self.initial,
                workspace=self.workspace,
                allow_fusion=local_kernel == "triton_csr",
            )
        return generator

    @property
    def fermion_modes(self) -> int:
        return (
            sum(n for n, f in zip(self.mode_counts, self.fermionic, strict=True) if f)
            if self.fermionic
            else 0
        )

    @property
    def edge_count(self) -> int:
        f = self.fermion_modes
        return edge_count(sum(self.mode_counts) - f, f, self.max_tier)

    @property
    def auxiliary_count(self) -> int:
        """Number of retained coefficients including the physical state."""
        f = self.fermion_modes
        return block_count(len(self.coefficients[0]) - f, f, self.max_tier)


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


Step = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
Capture = Callable[[Step, torch.Tensor, torch.Tensor], tuple[Step, torch.Tensor]]


@dataclass
class PreparedRK4:
    """Reusable numerical data only. The state and trajectory are fresh per call."""

    generator: Generator | ParityAction | None = None
    indices: torch.Tensor | None = None
    replay: Step | None = None

    def release_collectives(self) -> None:
        """Release captured exchanges without invalidating numerical results."""
        self.replay = None


def propagate(
    problem: Problem,
    *,
    capture: Capture | None = None,
    parity: bool = False,
    prepared: PreparedRK4 | None = None,
    local_kernel: str | None = None,
    reduce_max: Callable[[torch.Tensor], torch.Tensor] | None = None,
    rk_steps: list[RK4Interval] | None = None,
) -> tuple[torch.Tensor, float, tuple[torch.Tensor, ...]]:
    """Advance physical or operator-inserted blocks without normalization."""
    physical, defect, snapshots, finite = propagate_tensors(
        problem,
        capture=capture,
        parity=parity,
        prepared=prepared,
        rk_steps=rk_steps,
        local_kernel=local_kernel,
        reduce_max=reduce_max,
    )
    if reduce_max is not None:
        finite = reduce_max((~finite).float()) == 0
    check_finite(finite)
    return physical, defect, snapshots


def check_finite(finite: torch.Tensor) -> None:
    if not finite.all():
        raise _error(
            "non_finite_value", "nonfinite evolution; refine the time grid", "times"
        )


def propagate_tensors(
    problem: Problem,
    *,
    capture: Capture | None = None,
    parity: bool = False,
    prepared: PreparedRK4 | None = None,
    local_kernel: str | None = None,
    reduce_max: Callable[[torch.Tensor], torch.Tensor] | None = None,
    rk_steps: list[RK4Interval] | None = None,
) -> tuple[torch.Tensor, float, tuple[torch.Tensor, ...], torch.Tensor]:
    """Keep finite checks on device until the mapped parameter chunk is complete."""
    rho = problem.initial
    if parity:
        blocks = rho.new_zeros(problem.auxiliary_count, rho.numel() // 2)
        blocks[0] = pack_operator(rho)
    else:
        blocks = initial_blocks(problem)
    generator: Callable[[torch.Tensor], torch.Tensor]
    if not problem.couplings:
        from ..lindblad.generator import Liouvillian

        generator = Liouvillian(
            problem.hamiltonian, problem.collapse, hilbert_dimension=rho.size(-1)
        ).derivative
        state = blocks[0]
    else:
        if prepared is not None and prepared.generator is not None:
            generator = prepared.generator
        else:
            raw = problem.generator(local_kernel=local_kernel)
            gen = ParityAction(raw, ParityLayout.tiers(problem)) if parity else raw
            del raw
            if prepared is not None:
                prepared.generator = gen
            generator = gen
        state = blocks
    packing = None
    if problem.compression:
        packing = HermitianPacking(rho)
        full = generator
        state = packing.pack(state)

        def packed_derivative(x: torch.Tensor) -> torch.Tensor:
            return packing.pack(full(packing.unpack(x)))

        generator = packed_derivative
    keep_all = problem.store_hierarchy == "all" and bool(problem.couplings)
    snapshots = [state] if keep_all else []
    trajectory = [blocks[0].clone() if parity else rho]
    del blocks
    defect = 0.0
    intervals = problem.times.diff()
    warm = None
    replay = None
    if capture is not None and intervals.numel():

        def step(x: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
            return advance_interval(
                generator,
                x,
                dt,
                method=problem.method,
                solve_tolerance=problem.solve_tolerance,
                solve_max_iterations=_solve_max_iterations(
                    math.ceil(math.sqrt(x.numel()))
                ),
            )[0]

        replay = prepared.replay if prepared is not None else None
        if replay is None:
            replay, warm = capture(step, state, intervals[0])
            if prepared is not None:
                prepared.replay = replay
    adaptive_rhs = (
        stage_derivative(generator, problem.drives)
        if problem.rk_tolerance is not None
        else None
    )

    def error_norm(delta: torch.Tensor) -> torch.Tensor:
        error = packing.max_abs(delta) if packing is not None else delta.abs().amax()
        return reduce_max(error) if reduce_max is not None else error

    for index, duration in enumerate(intervals):
        if adaptive_rhs is not None:
            assert problem.rk_tolerance is not None
            state, stats = adaptive_interval(
                adaptive_rhs,
                state,
                problem.times[index] if problem.drives else None,
                duration,
                problem.rk_tolerance / len(intervals),
                error_norm=error_norm,
            )
            if rk_steps is not None:
                rk_steps.append(stats)
            residual = 0.0
        elif warm is not None:
            state, warm, residual = warm, None, 0.0
        elif replay is not None:
            state, residual = replay(state, duration), 0.0
        elif problem.drives:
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
        if packing is not None:
            trajectory.append(packing.unpack(state[0]))
        else:
            trajectory.append(state[0].clone() if problem.couplings else state)
    physical = torch.stack(trajectory)
    if parity:
        physical = unpack_blocks(physical)
    finite = torch.isfinite(physical).all() & torch.isfinite(state).all()
    if problem.couplings and problem.store_hierarchy == "final":
        if parity:
            assert isinstance(generator, ParityAction)
            snapshots.append(generator.layout.unpack(state))
        else:
            snapshots.append(state)
    return physical, defect, tuple(snapshots), finite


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
