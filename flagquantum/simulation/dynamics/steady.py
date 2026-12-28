"""Trace-constrained stationary solutions of static open-system generators."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from flagquantum.errors import CapabilityError, PlanningError
from flagquantum.simulation.numerics.matrix_free.linear_solve import gmres

from .dqme.evolution import Problem
from .integrators import SOLVE_RESTART
from .lindblad.generator import DEFAULT_DENSE_GENERATOR_BYTES, Liouvillian


@dataclass(frozen=True)
class StationarySolution:
    blocks: torch.Tensor
    residual: float
    method: str
    uniqueness_checked: bool


def solve(
    problem: Problem,
    *,
    method: str,
    tolerance: float | None,
    max_iterations: int | None,
    restart: int | None,
    budget: int | None,
) -> StationarySolution:
    """Remove the trace null direction using a rank-one term on the vacuum."""
    if problem.drives:
        raise CapabilityError("steadystate requires a time-independent Hamiltonian")
    if not problem.couplings and not problem.collapse:
        raise ValueError("unitary evolution alone has no unique steady state")
    if method not in ("auto", "direct", "gmres"):
        raise ValueError("method must be auto, direct or gmres")
    for key, value in (("max_iterations", max_iterations), ("restart", restart)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{key} must be a positive integer")
    rho = problem.initial
    tol = (
        (1e-5 if rho.dtype == torch.complex64 else 1e-10)
        if tolerance is None
        else tolerance
    )
    if type(tol) not in (float, int) or not 0 < tol < 1:
        raise ValueError("tolerance must lie strictly between zero and one")
    k = problem.auxiliary_count
    d = rho.size(-1)
    n = k * d * d
    matrix_bytes = n * n * rho.element_size()
    iterative = max_iterations is not None or restart is not None
    if method == "auto":
        method = (
            "direct"
            if n <= 256
            and not iterative
            and (budget is None or 3 * matrix_bytes <= budget)
            else "gmres"
        )
    window = min(restart or SOLVE_RESTART, n, max_iterations or n)
    if method == "direct":
        if iterative:
            raise ValueError("max_iterations and restart apply only to gmres")
        if matrix_bytes > DEFAULT_DENSE_GENERATOR_BYTES:
            raise PlanningError(
                "dense generator exceeds the allocation limit. Use method='gmres'"
            )
        workspace = 3 * matrix_bytes
    else:
        workspace = (window + 4) * n * rho.element_size() + 16 * (window + 1) ** 2
    if budget is not None and workspace > budget:
        raise PlanningError(
            f"steady-state workspace estimate {workspace} bytes exceeds remaining memory_limit_bytes"
        )
    derivative: Callable[[torch.Tensor], torch.Tensor]
    scale = None
    if problem.couplings:
        derivative = problem.generator()
        if method == "gmres":
            # Right preconditioning offsets the fast auxiliary decay without
            # changing the residual norm measured in the original equation.
            scale = (1 + derivative.decay).reciprocal().repeat_interleave(d * d)
    else:
        derivative = Liouvillian(
            problem.hamiltonian, problem.collapse, hilbert_dimension=d
        ).derivative

    # Columns represent independent hierarchy vectors, in block-major order.
    def action(columns: torch.Tensor) -> torch.Tensor:
        x = columns.T.reshape(-1, k, d, d)
        out = (
            derivative(x.transpose(0, 1)).transpose(0, 1)
            if problem.couplings
            else derivative(x[:, 0])
        )
        return out.reshape(-1, n).T

    trace = rho.new_zeros(n)
    trace[: d * d : d + 1] = 1
    rhs = trace / d
    if method == "direct":
        basis = torch.eye(n, device=rho.device, dtype=rho.dtype)
        constrained = torch.outer(rhs, trace) - action(basis)
        if int(torch.linalg.matrix_rank(constrained.detach())) < n:
            raise ValueError(
                "steady state is not unique or the constrained generator is numerically singular"
            )
        solution = torch.linalg.solve(constrained, rhs)
    else:

        def apply(y: torch.Tensor) -> torch.Tensor:
            x = y if scale is None else scale * y
            return rhs * torch.dot(trace, x) - action(x[:, None])[:, 0]

        solution, defect = gmres(
            apply,
            rhs,
            tolerance=tol / 2,
            max_iterations=max_iterations or max(2 * n, 4 * window),
            restart=window,
        )
        if scale is not None:
            solution = scale * solution
        if not math.isfinite(defect) or defect > tol:
            raise RuntimeError(
                f"steady-state GMRES did not converge (relative residual {defect:.3g})"
            )

    blocks = solution.reshape(k, d, d)
    physical = blocks[0].detach()
    with torch.no_grad():
        residual = float(torch.linalg.vector_norm(action(solution[:, None])))
        if (
            not math.isfinite(residual)
            or residual > tol
            or abs(physical.trace() - 1) > tol
        ):
            raise RuntimeError(
                f"steady-state residual or trace check failed (residual {residual:.3g})"
            )
        if (physical - physical.mH).abs().max() > tol:
            raise ValueError("steady state is not Hermitian. Check convergence")
        if torch.linalg.eigvalsh((physical + physical.mH) / 2).min() < -tol:
            raise ValueError(
                "steady state is not positive semidefinite. Check bath and hierarchy convergence"
            )
    return StationarySolution(blocks, residual, method, method == "direct")
