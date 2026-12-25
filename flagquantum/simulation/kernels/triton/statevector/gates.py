"""Differentiable gates and flat statevector launch entry points."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, cast

import torch

from ._flat import _cdiv, _require_flat_local_address

# Native forward AD pays two launches for the primal and its tangent.  Below
# this conservative A800 crossover, the functional fallback is cheaper.
_FUNCTORCH_NATIVE_CX_MIN_SEQUENCE = 8
# A800 measurements show the functional path is 2.4x faster at 16 qubits and
# 1.5x faster at 22 qubits for a single-qubit matrix tangent.  Keep the native
# implementation available for validation, but do not select it by default.
_FUNCTORCH_NATIVE_SINGLE_QUBIT_MATRIX = False


class _GateContext(Protocol):
    n_qubits: int

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, ...]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...

    def save_for_forward(self, *tensors: torch.Tensor) -> None: ...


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


def _functional_single_qubit_matrix(
    state: torch.Tensor, matrix: torch.Tensor, qubit: int, n_qubits: int
) -> torch.Tensor:
    """Apply a matrix with functional PyTorch operations under torch.func."""
    batch = state.shape[0]
    values = state.reshape(batch, 1 << qubit, 2, 1 << (n_qubits - qubit - 1))
    low, high = values[:, :, 0, :], values[:, :, 1, :]
    if matrix.ndim == 2:
        a, b = matrix[0, 0], matrix[0, 1]
        c, d = matrix[1, 0], matrix[1, 1]
    else:
        entries = matrix.reshape(-1, 2, 2)
        if entries.shape[0] == 1:
            entries = entries.expand(batch, -1, -1)
        a = entries[:, 0, 0].reshape(batch, 1, 1)
        b = entries[:, 0, 1].reshape(batch, 1, 1)
        c = entries[:, 1, 0].reshape(batch, 1, 1)
        d = entries[:, 1, 1].reshape(batch, 1, 1)
    return torch.stack((a * low + b * high, c * low + d * high), dim=2).reshape_as(
        state
    )


def _functional_cx_sequence(
    state: torch.Tensor,
    control_masks: torch.Tensor,
    target_masks: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    """Apply CNOT sequences without storage-dependent kernels under torch.func."""
    result = state
    for control_mask, target_mask in zip(
        control_masks.reshape(-1), target_masks.reshape(-1), strict=True
    ):
        control_bit = int(control_mask.item()).bit_length() - 1
        target_bit = int(target_mask.item()).bit_length() - 1
        control = n_qubits - control_bit - 1
        target = n_qubits - target_bit - 1
        tensor = result.reshape((result.shape[0],) + (2,) * n_qubits)
        control_axis = control + 1
        target_axis = target + 1 - int(target > control)
        zero, one = tensor.unbind(dim=control_axis)
        result = torch.stack(
            (zero, one.flip(target_axis)),
            dim=control_axis,
        ).reshape_as(result)
    return result


def _unwrap_single_functorch_level(
    tensor: torch.Tensor,
) -> torch.Tensor | None:
    """Return a storage-backed operand for a plain forward-AD transform."""
    functorch = getattr(torch._C, "_functorch", None)
    is_wrapped = getattr(functorch, "is_functorch_wrapped_tensor", None)
    get_unwrapped = getattr(functorch, "get_unwrapped", None)
    if not callable(is_wrapped) or not callable(get_unwrapped):
        return None
    if not is_wrapped(tensor):
        return tensor
    unwrapped = get_unwrapped(tensor)
    if not isinstance(unwrapped, torch.Tensor):
        return None
    if is_wrapped(unwrapped):
        return None
    return unwrapped


def _functorch_forward_ad_operands(
    tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Expose primal and tangent storage to a plain first-order forward AD.

    ``torch.func.jvp`` wraps operands in functorch tensors that do not expose a
    data pointer to Triton.  One functional wrapper can be removed safely and
    the result can be repacked with ``make_dual``.  Nested transforms such as
    ``vmap(jvp(...))`` keep another wrapper and must use the functional
    fallback to preserve their batch rules.
    """
    dual = torch.autograd.forward_ad.unpack_dual(tensor)  # type: ignore[no-untyped-call]
    primal = _unwrap_single_functorch_level(dual.primal)
    if primal is None:
        return None
    if dual.tangent is None:
        return primal, None
    tangent = _unwrap_single_functorch_level(dual.tangent)
    if tangent is None:
        return None
    return primal, tangent


def _functorch_forward_ad_single_qubit_matrix(
    state: torch.Tensor,
    matrix: torch.Tensor,
    qubit: int,
    n_qubits: int,
) -> torch.Tensor | None:
    state_operands = _functorch_forward_ad_operands(state)
    matrix_operands = _functorch_forward_ad_operands(matrix)
    if state_operands is None or matrix_operands is None:
        return None
    state_primal, state_tangent = state_operands
    matrix_primal, matrix_tangent = matrix_operands
    if state_tangent is None and matrix_tangent is None:
        return None
    apply_matrix: Callable[[torch.Tensor, torch.Tensor, int, int], torch.Tensor] = (
        _SingleQubitMatrix.apply
    )
    primal = apply_matrix(state_primal, matrix_primal, qubit, n_qubits)
    terms: list[torch.Tensor] = []
    if state_tangent is not None:
        terms.append(apply_matrix(state_tangent, matrix_primal, qubit, n_qubits))
    if matrix_tangent is not None:
        terms.append(apply_matrix(state_primal, matrix_tangent, qubit, n_qubits))
    tangent = terms[0]
    for term in terms[1:]:
        tangent = tangent + term
    return cast(
        torch.Tensor,
        torch.autograd.forward_ad.make_dual(primal, tangent),  # type: ignore[no-untyped-call]
    )


def _functorch_forward_ad_cx_sequence(
    state: torch.Tensor,
    control_masks: torch.Tensor,
    target_masks: torch.Tensor,
    reverse_control_masks: torch.Tensor,
    reverse_target_masks: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor | None:
    state_operands = _functorch_forward_ad_operands(state)
    if state_operands is None:
        return None
    state_primal, state_tangent = state_operands
    if state_tangent is None:
        return None
    mask_operands = tuple(
        _unwrap_single_functorch_level(mask)
        for mask in (
            control_masks,
            target_masks,
            reverse_control_masks,
            reverse_target_masks,
        )
    )
    if any(mask is None for mask in mask_operands):
        return None
    control, target, reverse_control, reverse_target = mask_operands
    assert control is not None
    assert target is not None
    assert reverse_control is not None
    assert reverse_target is not None
    apply_sequence: Callable[
        [
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            int,
        ],
        torch.Tensor,
    ] = _CXSequence.apply
    primal = apply_sequence(
        state_primal,
        control,
        target,
        reverse_control,
        reverse_target,
        n_qubits,
    )
    tangent = apply_sequence(
        state_tangent,
        control,
        target,
        reverse_control,
        reverse_target,
        n_qubits,
    )
    return cast(
        torch.Tensor,
        torch.autograd.forward_ad.make_dual(primal, tangent),  # type: ignore[no-untyped-call]
    )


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
        state: torch.Tensor,
        matrix: torch.Tensor,
        qubit: int,
        n_qubits: int,
    ) -> torch.Tensor:
        return _launch_single_qubit_matrix(state, matrix, int(qubit), int(n_qubits))

    @staticmethod
    def setup_context(
        ctx: _MatrixGateContext,
        inputs: tuple[torch.Tensor, torch.Tensor, int, int],
        output: torch.Tensor,
    ) -> None:
        del output
        state, matrix, qubit, n_qubits = inputs
        ctx.save_for_backward(state, matrix)
        ctx.save_for_forward(state, matrix)
        ctx.qubit = int(qubit)
        ctx.n_qubits = int(n_qubits)

    @staticmethod
    def jvp(
        ctx: _MatrixGateContext,
        state_tangent: torch.Tensor | None,
        matrix_tangent: torch.Tensor | None,
        qubit_tangent: None,
        n_qubits_tangent: None,
    ) -> torch.Tensor | None:
        del qubit_tangent, n_qubits_tangent
        state, matrix = ctx.saved_tensors
        # Explicit make_dual follows the same faster functional tangent route
        # as torch.func.jvp; primal and reverse still use the Triton kernels.
        result: torch.Tensor | None = None
        if state_tangent is not None:
            result = _functional_single_qubit_matrix(
                state_tangent, matrix, ctx.qubit, ctx.n_qubits
            )
        if matrix_tangent is not None:
            matrix_term = _functional_single_qubit_matrix(
                state, matrix_tangent, ctx.qubit, ctx.n_qubits
            )
            result = matrix_term if result is None else result + matrix_term
        return result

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
    if torch._C._are_functorch_transforms_active():
        if _FUNCTORCH_NATIVE_SINGLE_QUBIT_MATRIX:
            native = _functorch_forward_ad_single_qubit_matrix(
                state, matrix, qubit, n_qubits
            )
            if native is not None:
                return native
        return _functional_single_qubit_matrix(state, matrix, qubit, n_qubits)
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
        state: torch.Tensor,
        control_masks: torch.Tensor,
        target_masks: torch.Tensor,
        reverse_control_masks: torch.Tensor,
        reverse_target_masks: torch.Tensor,
        n_qubits: int,
    ) -> torch.Tensor:
        return _launch_cx_sequence(state, control_masks, target_masks, int(n_qubits))

    @staticmethod
    def setup_context(
        ctx: _GateContext,
        inputs: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            int,
        ],
        output: torch.Tensor,
    ) -> None:
        del output
        (
            _,
            control_masks,
            target_masks,
            reverse_control_masks,
            reverse_target_masks,
            n_qubits,
        ) = inputs
        ctx.save_for_backward(reverse_control_masks, reverse_target_masks)
        ctx.save_for_forward(control_masks, target_masks)
        ctx.n_qubits = int(n_qubits)

    @staticmethod
    def jvp(
        ctx: _GateContext,
        state_tangent: torch.Tensor | None,
        control_masks_tangent: None,
        target_masks_tangent: None,
        reverse_control_masks_tangent: None,
        reverse_target_masks_tangent: None,
        n_qubits_tangent: None,
    ) -> torch.Tensor | None:
        del (
            control_masks_tangent,
            target_masks_tangent,
            reverse_control_masks_tangent,
            reverse_target_masks_tangent,
            n_qubits_tangent,
        )
        if state_tangent is None:
            return None
        control_masks, target_masks = ctx.saved_tensors
        return _launch_cx_sequence(
            state_tangent, control_masks, target_masks, ctx.n_qubits
        )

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
    if torch._C._are_functorch_transforms_active():
        if control_masks.numel() >= _FUNCTORCH_NATIVE_CX_MIN_SEQUENCE:
            native = _functorch_forward_ad_cx_sequence(
                state,
                control_masks,
                target_masks,
                reverse_control_masks,
                reverse_target_masks,
                n_qubits,
            )
            if native is not None:
                return native
        return _functional_cx_sequence(state, control_masks, target_masks, n_qubits)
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
    "cx_sequence",
    "ry_rz_pair",
    "single_qubit_matrix",
]
