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


def _launch_rz_cx_ry_cx(
    state: torch.Tensor,
    rz: torch.Tensor,
    ry: torch.Tensor,
    rz_wire: int,
    control: int,
    target: int,
) -> torch.Tensor:
    kernel: Any = import_module(
        "flagquantum.simulation.kernels.triton.extensions.tle.statevector.program"
    )
    module: Any = getattr(torch, state.device.type)
    with module.device(state.device):
        return cast(
            torch.Tensor,
            kernel.launch_rz_cx_ry_cx(state, rz, ry, rz_wire, control, target),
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
    gate_names: tuple[str, ...] = (),
) -> torch.Tensor:
    state = torch.zeros((1, 2**n_qubits), dtype=torch.complex64, device=device)
    state[0, 0] = 1
    gates = tuple(zip(matrices, qubits, strict=True))
    fuse = bool(gate_names) and not (
        torch.is_grad_enabled() and any(matrix.requires_grad for matrix in matrices)
    )
    offset = 0
    while offset < len(gates):
        if fuse and gate_names[offset : offset + 4] == ("rz", "cx", "ry", "cx"):
            rz_wires, cx_wires, ry_wires, closing_wires = qubits[offset : offset + 4]
            control, target = cx_wires
            if (
                cx_wires == closing_wires
                and ry_wires == (target,)
                and rz_wires in ((control,), (target,))
            ):
                state = _launch_rz_cx_ry_cx(
                    state,
                    matrices[offset],
                    matrices[offset + 2],
                    rz_wires[0],
                    control,
                    target,
                )
                offset += 4
                continue
        matrix, gate_wires = gates[offset]
        state = cast(Callable[..., torch.Tensor], _ApplyMatrix.apply)(
            state, matrix, gate_wires
        )
        offset += 1
    return state
