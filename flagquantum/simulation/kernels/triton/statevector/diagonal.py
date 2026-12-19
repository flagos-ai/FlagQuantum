"""Native Triton application of local statevector diagonal operators."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .._precision import require_complex_operands, require_fp32_kernel

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit(do_not_specialize=["first_bit_position", "second_bit_position"])
def _complex64_local_diagonal_kernel(
    state_parts: tl.tensor,
    diagonal_parts: tl.tensor,
    output_parts: tl.tensor,
    amplitude_count: tl.tensor,
    batch_count: tl.tensor,
    state_batch_stride: tl.tensor,
    diagonal_batch_stride: tl.tensor,
    first_bit_position: tl.tensor,
    second_bit_position: tl.tensor,
    QUBIT_COUNT: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
) -> None:
    linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = amplitude_count * batch_count
    mask = linear < total
    batch = linear // amplitude_count
    amplitude = linear - batch * amplitude_count

    basis = (amplitude >> first_bit_position) & 1
    if QUBIT_COUNT == 2:
        basis = (basis << 1) | ((amplitude >> second_bit_position) & 1)
    diagonal_index = batch * diagonal_batch_stride + basis
    factor_real = tl.load(
        diagonal_parts + 2 * diagonal_index,
        mask=mask,
        other=0.0,
    )
    factor_imag = tl.load(
        diagonal_parts + 2 * diagonal_index + 1,
        mask=mask,
        other=0.0,
    )

    state_index = batch * state_batch_stride + amplitude
    value_real = tl.load(state_parts + 2 * state_index, mask=mask, other=0.0)
    value_imag = tl.load(state_parts + 2 * state_index + 1, mask=mask, other=0.0)
    output_real = factor_real * value_real - factor_imag * value_imag
    output_imag = factor_real * value_imag + factor_imag * value_real
    tl.store(output_parts + 2 * linear, output_real, mask=mask)
    tl.store(output_parts + 2 * linear + 1, output_imag, mask=mask)


def apply_complex64_local_diagonal(
    state: torch.Tensor,
    diagonal: torch.Tensor,
    *,
    qubits: tuple[int, ...],
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply one constant or batch-resolved local diagonal operator.

    ``qubits`` defines the basis order of the diagonal entries. The first qubit
    contributes the most significant operator-basis bit.
    """

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
        or state.is_conj()
        or state.is_neg()
    ):
        raise ValueError(
            "Triton local diagonal requires contiguous CUDA complex64 [B, 2**n]"
        )
    amplitude_count = int(state.shape[1])
    if (
        state.shape[0] < 1
        or amplitude_count < 2
        or amplitude_count & (amplitude_count - 1)
    ):
        raise ValueError("Triton local diagonal requires a nonempty power-of-two state")
    if len(qubits) not in {1, 2}:
        raise ValueError("Triton local diagonal requires one or two qubits")
    normalized_qubits = tuple(int(qubit) for qubit in qubits)
    n_qubits = amplitude_count.bit_length() - 1
    if len(set(normalized_qubits)) != len(normalized_qubits) or any(
        not 0 <= qubit < n_qubits for qubit in normalized_qubits
    ):
        raise ValueError("Triton local diagonal requires distinct local qubits")
    if state.requires_grad or diagonal.requires_grad:
        raise ValueError("Triton local diagonal is a forward-only kernel")

    operator_size = 1 << len(normalized_qubits)
    if diagonal.ndim == 1:
        if diagonal.shape != (operator_size,):
            raise ValueError("diagonal length must equal 2**len(qubits)")
        diagonal_batch_stride = 0
    elif diagonal.ndim == 2:
        if diagonal.shape[1] != operator_size or diagonal.shape[0] not in {
            1,
            state.shape[0],
        }:
            raise ValueError(
                "batched diagonal must have shape [1 or batch, 2**len(qubits)]"
            )
        diagonal_batch_stride = 0 if diagonal.shape[0] == 1 else operator_size
    else:
        raise ValueError("diagonal must have rank one or two")
    diagonal = diagonal.to(device=state.device, dtype=state.dtype).contiguous()

    output = torch.empty_like(state) if output is None else output
    if (
        output.shape != state.shape
        or output.dtype != state.dtype
        or output.device != state.device
        or not output.is_contiguous()
    ):
        raise ValueError(
            "Triton local diagonal output must be contiguous and match the input"
        )

    bit_positions = tuple(n_qubits - 1 - qubit for qubit in normalized_qubits)
    second_bit_position = bit_positions[1] if len(bit_positions) == 2 else 0
    block = 256
    _complex64_local_diagonal_kernel[(triton.cdiv(state.numel(), block),)](
        torch.view_as_real(state),
        torch.view_as_real(diagonal),
        torch.view_as_real(output),
        amplitude_count,
        state.shape[0],
        state.stride(0),
        diagonal_batch_stride,
        bit_positions[0],
        second_bit_position,
        QUBIT_COUNT=len(bit_positions),
        BLOCK=block,
        num_warps=8,
        num_stages=2,
    )
    return output


@jit
def _apply_diagonal_region(
    state: tl.tensor,
    diagonals: tl.tensor,
    positions: tl.tensor,
    output: tl.tensor,
    n: tl.constexpr,
    length: tl.constexpr,
    block: tl.constexpr,
) -> None:
    amplitude = tl.program_id(0) * block + tl.arange(0, block)
    valid = amplitude < n
    real = tl.load(state + 2 * amplitude, mask=valid, other=0.0)
    imag = tl.load(state + 2 * amplitude + 1, mask=valid, other=0.0)
    for gate in tl.static_range(length):
        first = tl.load(positions + 2 * gate)
        second = tl.load(positions + 2 * gate + 1)
        basis = (((amplitude >> first) & 1) << 1) | ((amplitude >> second) & 1)
        diagonal_offset = 2 * (4 * gate + basis)
        factor_real = tl.load(diagonals + diagonal_offset)
        factor_imag = tl.load(diagonals + diagonal_offset + 1)
        real, imag = (
            real * factor_real - imag * factor_imag,
            real * factor_imag + imag * factor_real,
        )
    tl.store(output + 2 * amplitude, real, mask=valid)
    tl.store(output + 2 * amplitude + 1, imag, mask=valid)


def launch_two_qubit_diagonal_region(
    state: torch.Tensor,
    matrices: tuple[torch.Tensor, ...],
    qubits: tuple[tuple[int, ...], ...],
) -> torch.Tensor:
    """Apply ordered two-qubit diagonal gates with one statevector pass."""

    n_qubits = state.numel().bit_length() - 1
    positions = torch.tensor(
        [n_qubits - 1 - qubit for pair in qubits for qubit in pair],
        dtype=torch.int32,
        device="cpu",
        pin_memory=True,
    ).to(state.device, non_blocking=True)
    diagonals = torch.stack([matrix.diagonal() for matrix in matrices])
    output = torch.empty_like(state)
    block = 256
    _apply_diagonal_region[(triton.cdiv(state.numel(), block),)](
        torch.view_as_real(state),
        torch.view_as_real(diagonals),
        positions,
        torch.view_as_real(output),
        n=state.numel(),
        length=len(matrices),
        block=block,
    )
    return output


def apply(
    state: torch.Tensor,
    diagonal: torch.Tensor,
    *,
    qubits: tuple[int, ...],
    out: torch.Tensor | None = None,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply a one- or two-qubit diagonal to a contiguous CUDA complex64 state.

    The inputs must share a dtype and device. The launcher computes with FP32
    components, returns complex64, and supports forward execution. If supplied,
    `out` must match the state and use storage distinct from both inputs.
    """
    require_complex_operands(state, diagonal)
    require_fp32_kernel(state, compute_dtype=compute_dtype)
    if out is not None and out.layout != torch.strided:
        raise ValueError("diagonal output must be strided")
    if out is not None and out.device == state.device:
        output_storage = out.untyped_storage().data_ptr()
        if any(
            output_storage == operand.untyped_storage().data_ptr()
            for operand in (state, diagonal)
        ):
            raise ValueError("diagonal output must not share storage with its inputs")
    return apply_complex64_local_diagonal(state, diagonal, qubits=qubits, output=out)


__all__ = ["apply", "apply_complex64_local_diagonal"]
