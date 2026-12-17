"""Differentiable gates and flat statevector launch entry points."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import torch

from ._flat import _cdiv, _require_flat_local_address
from .sharding.control import (
    apply_complex64_local_cx_inplace,
    apply_complex64_local_cx_segment,
    pack_complex64_control_one,
    unpack_complex64_control_one,
)
from .sharding.local import (
    apply_complex64_local_1q,
    apply_complex64_local_2q,
    apply_complex64_transpose_1q_inplace,
)


class _GateContext(Protocol):
    n_qubits: int

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, ...]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _MatrixGateContext(_GateContext, Protocol):
    qubit: int


def ry_rz_pair(
    state: torch.Tensor,
    ry_angles: torch.Tensor,
    rz_angles: torch.Tensor,
    *,
    qubit: int,
    n_qubits: int,
) -> torch.Tensor:
    """Apply one RY then RZ pair with a single flat-state CUDA kernel."""

    _require_flat_local_address(state)

    if not state.is_cuda or state.dtype != torch.complex64:
        raise ValueError("ry_rz_pair requires a CUDA complex64 state")
    if ry_angles.shape != rz_angles.shape or ry_angles.shape != (state.shape[0], 1):
        raise ValueError("RY/RZ angles must have shape [batch, 1]")
    if not state.is_contiguous():
        state = state.contiguous()
    ry_angles = ry_angles.contiguous()
    rz_angles = rz_angles.contiguous()
    output_parts = torch.empty(
        *state.shape, 2, dtype=torch.float32, device=state.device
    )
    pairs_per_batch = 2 ** (n_qubits - 1)
    pair_count = state.shape[0] * pairs_per_batch
    block_size = 256
    from .gate_jit import _ry_rz_pair_kernel

    _ry_rz_pair_kernel[(_cdiv(pair_count, block_size),)](
        torch.view_as_real(state),
        ry_angles,
        rz_angles,
        output_parts,
        pair_count,
        pairs_per_batch=pairs_per_batch,
        amplitudes_per_batch=2**n_qubits,
        target_mask=1 << (n_qubits - 1 - qubit),
        angle_batch_stride=ry_angles.stride(0),
        block_size=block_size,
        num_warps=8,
        num_stages=2,
    )
    return torch.view_as_complex(output_parts)


def _launch_cx_sequence(
    state: torch.Tensor,
    control_masks: torch.Tensor,
    target_masks: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    _require_flat_local_address(state)
    if not state.is_contiguous():
        state = state.contiguous()
    output_parts = torch.empty(
        *state.shape, 2, dtype=torch.float32, device=state.device
    )
    element_count = state.numel()
    block_size = 256
    from .gate_jit import _cx_sequence_kernel

    _cx_sequence_kernel[(_cdiv(element_count, block_size),)](
        torch.view_as_real(state),
        output_parts,
        control_masks,
        target_masks,
        element_count,
        amplitudes_per_batch=2**n_qubits,
        sequence_length=control_masks.numel(),
        block_size=block_size,
        num_warps=8,
        num_stages=2,
    )
    return torch.view_as_complex(output_parts)


def _launch_single_qubit_matrix(
    state: torch.Tensor, matrix: torch.Tensor, qubit: int, n_qubits: int
) -> torch.Tensor:
    _require_flat_local_address(state)
    if not state.is_contiguous():
        state = state.contiguous()
    matrix = matrix.contiguous()
    output_parts = torch.empty(
        *state.shape, 2, dtype=torch.float32, device=state.device
    )
    pairs_per_batch = 2 ** (n_qubits - 1)
    pair_count = state.shape[0] * pairs_per_batch
    block_size = 256
    from .gate_jit import _single_qubit_matrix_kernel

    _single_qubit_matrix_kernel[(_cdiv(pair_count, block_size),)](
        torch.view_as_real(state),
        torch.view_as_real(matrix),
        output_parts,
        pair_count,
        pairs_per_batch=pairs_per_batch,
        amplitudes_per_batch=2**n_qubits,
        target_mask=1 << (n_qubits - 1 - qubit),
        matrix_batch_stride=0 if matrix.ndim == 2 else matrix.stride(0),
        block_size=block_size,
        num_warps=8,
        num_stages=2,
    )
    return torch.view_as_complex(output_parts)


def _launch_single_qubit_matrix_backward(
    state: torch.Tensor,
    gradient: torch.Tensor,
    matrix: torch.Tensor,
    qubit: int,
    n_qubits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gradient = gradient.contiguous()
    _require_flat_local_address(gradient)
    adjoint = matrix.conj().transpose(-2, -1).contiguous()
    state_gradient_parts = torch.empty(
        *state.shape, 2, dtype=torch.float32, device=state.device
    )
    pairs_per_batch = 2 ** (n_qubits - 1)
    block_size = 1024
    blocks_per_batch = _cdiv(pairs_per_batch, block_size)
    partial_parts = torch.zeros(
        state.shape[0],
        2,
        2,
        2,
        dtype=torch.float32,
        device=state.device,
    )
    from .gate_jit import _single_qubit_matrix_backward_kernel

    _single_qubit_matrix_backward_kernel[(blocks_per_batch, state.shape[0])](
        torch.view_as_real(state),
        torch.view_as_real(gradient),
        torch.view_as_real(adjoint),
        state_gradient_parts,
        partial_parts,
        pairs_per_batch=pairs_per_batch,
        amplitudes_per_batch=2**n_qubits,
        target_mask=1 << (n_qubits - 1 - qubit),
        matrix_batch_stride=0 if matrix.ndim == 2 else matrix.stride(0),
        block_size=block_size,
        num_warps=8,
        num_stages=2,
    )
    matrix_gradient = torch.view_as_complex(partial_parts)
    if matrix.ndim == 2:
        matrix_gradient = matrix_gradient.sum(dim=0)
    return torch.view_as_complex(state_gradient_parts), matrix_gradient


class _SingleQubitMatrix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _MatrixGateContext,
        state: torch.Tensor,
        matrix: torch.Tensor,
        qubit: int,
        n_qubits: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(state, matrix)
        ctx.qubit = int(qubit)
        ctx.n_qubits = int(n_qubits)
        return _launch_single_qubit_matrix(state, matrix, ctx.qubit, ctx.n_qubits)

    @staticmethod
    def backward(
        ctx: _MatrixGateContext, gradient: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        state, matrix = ctx.saved_tensors
        gradient = gradient.resolve_conj().resolve_neg()
        state_gradient, matrix_gradient = _launch_single_qubit_matrix_backward(
            state,
            gradient,
            matrix,
            ctx.qubit,
            ctx.n_qubits,
        )
        return state_gradient, matrix_gradient, None, None


def single_qubit_matrix(
    state: torch.Tensor, matrix: torch.Tensor, *, qubit: int, n_qubits: int
) -> torch.Tensor:
    """Apply a 2x2 matrix with a differentiable flat-state CUDA kernel."""

    if not state.is_cuda or state.dtype != torch.complex64:
        raise ValueError("single_qubit_matrix requires a CUDA complex64 state")
    if matrix.shape not in {(2, 2), (state.shape[0], 2, 2)}:
        raise ValueError("matrix must have shape [2, 2] or [batch, 2, 2]")
    apply: Callable[[torch.Tensor, torch.Tensor, int, int], object] = (
        _SingleQubitMatrix.apply
    )
    result = apply(state, matrix, qubit, n_qubits)
    if not isinstance(result, torch.Tensor):
        raise TypeError("Single-qubit matrix autograd must return a tensor")
    return result


class _CXSequence(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _GateContext,
        state: torch.Tensor,
        control_masks: torch.Tensor,
        target_masks: torch.Tensor,
        reverse_control_masks: torch.Tensor,
        reverse_target_masks: torch.Tensor,
        n_qubits: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(reverse_control_masks, reverse_target_masks)
        ctx.n_qubits = int(n_qubits)
        return _launch_cx_sequence(state, control_masks, target_masks, ctx.n_qubits)

    @staticmethod
    def backward(
        ctx: _GateContext, gradient: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None, None]:
        gradient = gradient.resolve_conj().resolve_neg()
        reverse_control_masks, reverse_target_masks = ctx.saved_tensors
        return (
            _launch_cx_sequence(
                gradient,
                reverse_control_masks,
                reverse_target_masks,
                ctx.n_qubits,
            ),
            None,
            None,
            None,
            None,
            None,
        )


def cx_sequence(
    state: torch.Tensor,
    *,
    control_masks: torch.Tensor,
    target_masks: torch.Tensor,
    reverse_control_masks: torch.Tensor,
    reverse_target_masks: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    """Apply a sequence of CNOT gates with one flat-state CUDA kernel."""

    if not state.is_cuda or state.dtype != torch.complex64:
        raise ValueError("cx_sequence requires a CUDA complex64 state")
    if control_masks.shape != target_masks.shape or control_masks.numel() < 2:
        raise ValueError("cx_sequence requires at least two matched gates")
    apply: Callable[..., object] = _CXSequence.apply
    result = apply(
        state,
        control_masks,
        target_masks,
        reverse_control_masks,
        reverse_target_masks,
        n_qubits,
    )
    if not isinstance(result, torch.Tensor):
        raise TypeError("CX sequence autograd must return a tensor")
    return result


__all__ = [
    "apply_complex64_local_1q",
    "apply_complex64_local_2q",
    "apply_complex64_local_cx_inplace",
    "apply_complex64_local_cx_segment",
    "apply_complex64_transpose_1q_inplace",
    "cx_sequence",
    "pack_complex64_control_one",
    "ry_rz_pair",
    "single_qubit_matrix",
    "unpack_complex64_control_one",
]
