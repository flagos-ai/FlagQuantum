from __future__ import annotations

from collections.abc import Callable

import torch

from flagquantum.simulation.numerics.matrix_free.exponential import exponential_action


def _krylov_exponential_interval(
    derivative: Callable[[torch.Tensor], torch.Tensor],
    state: torch.Tensor,
    step: float,
    *,
    tolerance: float,
    max_iterations: int,
    restart: int,
) -> tuple[torch.Tensor, float]:
    """Advance a whole interval by one matrix-free exponential step.

    The exponential acts on the vectorized state, and the generator is applied
    there through the density form: for the row-major vectorization
    ``Tensor.reshape(-1)`` gives, ``vec(d rho / dt)`` equals ``L vec(rho)``, so
    reshaping a Krylov vector into a density matrix, applying the density-form
    generator and reshaping back is an application of ``L`` that never forms it.
    A leading batch axis is folded into that vector, where the generator is
    block diagonal and one Krylov window advances every member.
    """

    shape = state.shape

    def apply(vector: torch.Tensor) -> torch.Tensor:
        matrix = vector.reshape(shape)
        return derivative(matrix).reshape(-1)

    advanced, relative = exponential_action(
        apply,
        step,
        state.reshape(-1),
        tolerance=tolerance,
        max_iterations=max_iterations,
        restart=restart,
    )
    return advanced.reshape(shape), relative
