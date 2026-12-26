"""Triton matrix application with arbitrary ordered gate qubits."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, cast

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from .._jit import Kernel, jit
else:
    from triton import jit


@jit
def _load_state(pointer: tl.tensor, valid: tl.tensor) -> tl.tensor:
    return tl.load(pointer, mask=valid, other=0.0)


def _select_state_load(state: torch.Tensor) -> Kernel:
    if state.device.type == "cuda":
        return _load_state
    module = import_module("..extensions.tle.statevector.program", __package__)
    return cast("Kernel", module.load_state)


@jit
def _apply_matrix(
    state: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    n: tl.constexpr,
    bits: tl.constexpr,
    dim: tl.constexpr,
    block: tl.constexpr,
    load_state: tl.constexpr,
    acc_dtype: tl.constexpr,
) -> None:
    _apply_matrix_entries(
        state,
        matrix,
        output,
        n,
        bits,
        dim,
        block,
        load_state,
        n > 1 << 30,
        acc_dtype,
    )


@jit
def _apply_matrix_entries(
    state: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    n: tl.tensor,
    bits: tl.tensor,
    dim: tl.constexpr,
    block: tl.constexpr,
    load_state: tl.constexpr,
    wide: tl.constexpr,
    acc_dtype: tl.constexpr,
) -> None:
    index = tl.program_id(0) * block + tl.arange(0, block)
    if wide:
        index = index.to(tl.int64)
    valid = index < n
    base = index
    row = tl.full((block,), 0, tl.int32)
    for position in tl.static_range(len(bits)):
        bit = bits[position]
        row = row | (((index >> bit) & 1) << (len(bits) - position - 1))
        base = base & ~(1 << bit)
    real = tl.full((block,), 0, acc_dtype)
    imag = tl.full((block,), 0, acc_dtype)
    for column in range(dim):
        source = base
        for position in tl.static_range(len(bits)):
            value = ((column >> (len(bits) - position - 1)) & 1).to(index.dtype)
            source = source | (value << bits[position])
        ar = load_state(state + 2 * source, valid)
        ai = load_state(state + 2 * source + 1, valid)
        mr = tl.load(matrix + 2 * (row * dim + column), mask=valid, other=0.0)
        mi = tl.load(matrix + 2 * (row * dim + column) + 1, mask=valid, other=0.0)
        real += mr * ar - mi * ai
        imag += mr * ai + mi * ar
    tl.store(output + 2 * index, real, mask=valid)
    tl.store(output + 2 * index + 1, imag, mask=valid)


@jit(do_not_specialize=["size", "first", "second"])
def _apply_wide_small_matrix(
    state: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    size: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    width: tl.constexpr,
    block: tl.constexpr,
) -> None:
    if width == 1:
        _apply_matrix_entries(
            state,
            matrix,
            output,
            size,
            (first,),
            2,
            block,
            _load_state,
            True,
            tl.float32,
        )
    else:
        _apply_matrix_entries(
            state,
            matrix,
            output,
            size,
            (first, second),
            4,
            block,
            _load_state,
            True,
            tl.float32,
        )


@jit
def _mix_pair(
    a_real: tl.tensor,
    a_imag: tl.tensor,
    b_real: tl.tensor,
    b_imag: tl.tensor,
    matrix: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    m00r, m00i = tl.load(matrix), tl.load(matrix + 1)
    m01r, m01i = tl.load(matrix + 2), tl.load(matrix + 3)
    m10r, m10i = tl.load(matrix + 4), tl.load(matrix + 5)
    m11r, m11i = tl.load(matrix + 6), tl.load(matrix + 7)
    return (
        (m00r * a_real - m00i * a_imag) + (m01r * b_real - m01i * b_imag),
        (m00r * a_imag + m00i * a_real) + (m01r * b_imag + m01i * b_real),
        (m10r * a_real - m10i * a_imag) + (m11r * b_real - m11i * b_imag),
        (m10r * a_imag + m10i * a_real) + (m11r * b_imag + m11i * b_real),
    )


@jit(do_not_specialize=["groups", "first_bit", "second_bit"])
def _apply_two_local_matrices(
    state: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    output: tl.tensor,
    groups: tl.tensor,
    first_bit: tl.tensor,
    second_bit: tl.tensor,
    block: tl.constexpr,
    use_int64: tl.constexpr,
) -> None:
    program = tl.program_id(0)
    if use_int64:
        program = program.to(tl.int64)
    group = program * block + tl.arange(0, block)
    valid = group < groups
    bits = (tl.minimum(first_bit, second_bit), tl.maximum(first_bit, second_bit))
    index00 = group
    for position in tl.static_range(2):
        bit = bits[position]
        lower = index00 & ((1 << bit) - 1)
        index00 = ((index00 - lower) << 1) + lower
    index01 = index00 | (1 << second_bit)
    index10 = index00 | (1 << first_bit)
    index11 = index10 | (1 << second_bit)

    r00 = _load_state(state + 2 * index00, valid)
    i00 = _load_state(state + 2 * index00 + 1, valid)
    r01 = _load_state(state + 2 * index01, valid)
    i01 = _load_state(state + 2 * index01 + 1, valid)
    r10 = _load_state(state + 2 * index10, valid)
    i10 = _load_state(state + 2 * index10 + 1, valid)
    r11 = _load_state(state + 2 * index11, valid)
    i11 = _load_state(state + 2 * index11 + 1, valid)

    # Apply the first matrix on the first bit, then the second on the other bit.
    r00, i00, r10, i10 = _mix_pair(r00, i00, r10, i10, first)
    r01, i01, r11, i11 = _mix_pair(r01, i01, r11, i11, first)
    r00, i00, r01, i01 = _mix_pair(r00, i00, r01, i01, second)
    r10, i10, r11, i11 = _mix_pair(r10, i10, r11, i11, second)

    tl.store(output + 2 * index00, r00, mask=valid)
    tl.store(output + 2 * index00 + 1, i00, mask=valid)
    tl.store(output + 2 * index01, r01, mask=valid)
    tl.store(output + 2 * index01 + 1, i01, mask=valid)
    tl.store(output + 2 * index10, r10, mask=valid)
    tl.store(output + 2 * index10 + 1, i10, mask=valid)
    tl.store(output + 2 * index11, r11, mask=valid)
    tl.store(output + 2 * index11 + 1, i11, mask=valid)


def launch_two_local_matrices(
    state: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    first_qubit: int,
    second_qubit: int,
) -> torch.Tensor:
    """Apply two single-qubit matrices to disjoint qubits in one CUDA kernel."""

    output = torch.empty_like(state)
    n_qubits = state.numel().bit_length() - 1
    groups = state.numel() // 4
    block = 256
    _apply_two_local_matrices[(triton.cdiv(groups, block),)](
        torch.view_as_real(state),
        torch.view_as_real(first),
        torch.view_as_real(second),
        torch.view_as_real(output),
        groups=groups,
        first_bit=n_qubits - first_qubit - 1,
        second_bit=n_qubits - second_qubit - 1,
        block=block,
        use_int64=state.numel() > 2**30,
    )
    return output


@jit
def _apply_rz_cx_ry_cx(
    state: tl.tensor,
    rz: tl.tensor,
    ry: tl.tensor,
    output: tl.tensor,
    pairs: tl.constexpr,
    rz_bit: tl.constexpr,
    control_bit: tl.constexpr,
    target_bit: tl.constexpr,
    block: tl.constexpr,
    load_state: tl.constexpr,
    use_int64: tl.constexpr,
) -> None:
    program = tl.program_id(0)
    if use_int64:
        program = program.to(tl.int64)
    pair = program * block + tl.arange(0, block)
    valid = pair < pairs
    low_mask = (1 << target_bit) - 1
    index0 = (pair & low_mask) | ((pair & ~low_mask) << 1)
    index1 = index0 | (1 << target_bit)

    r0 = load_state(state + 2 * index0, valid)
    i0 = load_state(state + 2 * index0 + 1, valid)
    r1 = load_state(state + 2 * index1, valid)
    i1 = load_state(state + 2 * index1 + 1, valid)
    phase0 = ((index0 >> rz_bit) & 1) * 6
    phase1 = ((index1 >> rz_bit) & 1) * 6
    pr0, pi0 = tl.load(rz + phase0), tl.load(rz + phase0 + 1)
    pr1, pi1 = tl.load(rz + phase1), tl.load(rz + phase1 + 1)
    zr0, zi0 = r0 * pr0 - i0 * pi0, r0 * pi0 + i0 * pr0
    zr1, zi1 = r1 * pr1 - i1 * pi1, r1 * pi1 + i1 * pr1

    # X RY(theta) X equals RY(-theta) on the active control branch.
    cosine = tl.load(ry)
    sine = tl.load(ry + 4)
    sine = tl.where(((index0 >> control_bit) & 1) != 0, -sine, sine)
    tl.store(output + 2 * index0, cosine * zr0 - sine * zr1, mask=valid)
    tl.store(output + 2 * index0 + 1, cosine * zi0 - sine * zi1, mask=valid)
    tl.store(output + 2 * index1, sine * zr0 + cosine * zr1, mask=valid)
    tl.store(output + 2 * index1 + 1, sine * zi0 + cosine * zi1, mask=valid)


def launch_rz_cx_ry_cx(
    state: torch.Tensor,
    rz: torch.Tensor,
    ry: torch.Tensor,
    rz_qubit: int,
    control: int,
    target: int,
) -> torch.Tensor:
    output = torch.empty_like(state)
    n_qubits = state.numel().bit_length() - 1
    pairs = state.numel() // 2
    block = 128
    _apply_rz_cx_ry_cx[(triton.cdiv(pairs, block),)](
        torch.view_as_real(state),
        torch.view_as_real(rz),
        torch.view_as_real(ry),
        torch.view_as_real(output),
        pairs=pairs,
        rz_bit=n_qubits - rz_qubit - 1,
        control_bit=n_qubits - control - 1,
        target_bit=n_qubits - target - 1,
        block=block,
        load_state=_select_state_load(state),
        use_int64=state.numel() > 2**30,
    )
    return output


def launch_matrix(
    state: torch.Tensor, matrix: torch.Tensor, qubits: tuple[int, ...]
) -> torch.Tensor:
    output = torch.empty_like(state)
    n_qubits = state.numel().bit_length() - 1
    if (
        state.is_cuda
        and state.dtype == torch.complex64
        and len(qubits) in (1, 2)
        and not _apply_matrix.pre_run_hooks
    ):
        from .tiles.small import _apply_small_matrix

        bits = tuple(n_qubits - wire - 1 for wire in qubits)
        if len(bits) == 2 and min(bits) >= 3:
            from .tiles.grouped import apply_grouped_matrix

            groups = state.numel() // 4
            apply_grouped_matrix[(triton.cdiv(groups, 128),)](
                state.view(torch.uint64),
                torch.view_as_real(matrix),
                output.view(torch.uint64),
                groups,
                *bits,
                block=128,
                wide=n_qubits > 30,
            )
            return output
        kernel = _apply_wide_small_matrix if n_qubits > 30 else _apply_small_matrix
        kernel[(triton.cdiv(state.numel(), 128),)](
            torch.view_as_real(state),
            torch.view_as_real(matrix),
            torch.view_as_real(output),
            state.numel(),
            bits[0],
            bits[1] if len(bits) == 2 else 0,
            width=len(bits),
            block=128,
        )
        return output
    _apply_matrix[(triton.cdiv(state.numel(), 128),)](
        torch.view_as_real(state),
        torch.view_as_real(matrix),
        torch.view_as_real(output),
        n=state.numel(),
        bits=tuple(n_qubits - wire - 1 for wire in qubits),
        dim=matrix.shape[0],
        block=128,
        load_state=_select_state_load(state),
        acc_dtype=tl.float64 if state.dtype == torch.complex128 else tl.float32,
    )
    return output
