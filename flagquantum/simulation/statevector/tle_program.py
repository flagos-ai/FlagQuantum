"""Differentiable matrix evolution with FlagTree TLE kernels."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any, cast

import torch
from torch.autograd.function import once_differentiable


def _launch(
    state: torch.Tensor, matrix: torch.Tensor, qubits: tuple[int, ...]
) -> torch.Tensor:
    kernel: Any = import_module(
        "flagquantum.simulation.kernels.triton.extensions.tle.statevector.program"
    )
    module: Any = getattr(torch, state.device.type)
    with module.device(state.device):
        return cast(
            torch.Tensor,
            kernel.launch_matrix(state.contiguous(), matrix.contiguous(), qubits),
        )


class _ApplyMatrix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, state: torch.Tensor, matrix: torch.Tensor, qubits: tuple[int, ...]
    ) -> torch.Tensor:
        ctx.save_for_backward(state, matrix)
        ctx.qubits = qubits
        return _launch(state, matrix, qubits)

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, upstream: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        state, matrix = ctx.saved_tensors
        state_gradient = matrix_gradient = None
        if ctx.needs_input_grad[0]:
            state_gradient = _launch(upstream, matrix.mH.resolve_conj(), ctx.qubits)
        if ctx.needs_input_grad[1]:
            n_qubits = state.numel().bit_length() - 1
            order = (*ctx.qubits, *(w for w in range(n_qubits) if w not in ctx.qubits))
            # The gate-matrix VJP uses Torch; reverse state evolution uses TLE.
            before = (
                state.reshape((2,) * n_qubits)
                .permute(order)
                .reshape(matrix.shape[0], -1)
            )
            after = (
                upstream.reshape((2,) * n_qubits)
                .permute(order)
                .reshape(matrix.shape[0], -1)
            )
            matrix_gradient = after @ before.mH
        return state_gradient, matrix_gradient, None


def evolve_matrix_program(
    matrices: tuple[torch.Tensor, ...],
    *,
    qubits: tuple[tuple[int, ...], ...],
    n_qubits: int,
    device: str,
) -> torch.Tensor:
    state = torch.zeros((1, 2**n_qubits), dtype=torch.complex64, device=device)
    state[0, 0] = 1
    for matrix, gate_wires in zip(matrices, qubits, strict=True):
        state = cast(Callable[..., torch.Tensor], _ApplyMatrix.apply)(
            state, matrix, gate_wires
        )
    return state
