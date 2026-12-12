from __future__ import annotations

from collections.abc import Callable

import torch

from flagquantum.simulation.numerics.matrix_free.linear_solve import gmres


def _crank_nicolson_interval(
    derivative: Callable[[torch.Tensor], torch.Tensor],
    state: torch.Tensor,
    step: torch.Tensor,
    *,
    tolerance: float,
    max_iterations: int,
    restart: int,
    substeps: int,
) -> tuple[torch.Tensor, float]:
    """Take the interval's trapezoidal substeps through matrix-free solves."""

    residual = 0.0
    for _ in range(substeps):
        state, residual = _crank_nicolson_step(
            derivative,
            state,
            step,
            tolerance=tolerance,
            max_iterations=max_iterations,
            restart=restart,
        )
    return state, residual


def _crank_nicolson_step(
    derivative: Callable[[torch.Tensor], torch.Tensor],
    state: torch.Tensor,
    step: torch.Tensor,
    *,
    tolerance: float,
    max_iterations: int,
    restart: int,
) -> tuple[torch.Tensor, float]:
    """Take one second-order trapezoidal step through a matrix-free solve.

    A leading batch axis is folded into the solved vector: the generator acts
    on every member independently, so the flattened operator is block diagonal
    and one solve advances the whole batch. The reported residual is the
    relative defect of that flat vector.
    """

    shape = state.shape

    def apply(vector: torch.Tensor) -> torch.Tensor:
        matrix = vector.reshape(shape)
        return (matrix - (step / 2) * derivative(matrix)).reshape(-1)

    rhs = (state + (step / 2) * derivative(state)).reshape(-1)
    solution, residual = gmres(
        apply,
        rhs,
        tolerance=tolerance,
        max_iterations=max_iterations,
        restart=restart,
    )
    return solution.reshape(shape), residual
