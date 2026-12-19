"""Triton gate definitions imported only by JIT launches and offline builds."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit(do_not_specialize=["bit_position"])
def _complex64_local_1q_kernel(
    state_parts: tl.tensor,
    matrix_parts: tl.tensor,
    output_parts: tl.tensor,
    pair_count: tl.tensor,
    batch_count: tl.tensor,
    state_batch_stride: tl.tensor,
    bit_position: tl.tensor,
    BLOCK_PAIRS: tl.constexpr,  # noqa: N803
) -> None:
    linear = tl.program_id(0) * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS)
    total_pairs = pair_count * batch_count
    mask = linear < total_pairs
    batch = linear // pair_count
    pair = linear - batch * pair_count
    low_mask = (1 << bit_position) - 1
    low = pair & low_mask
    base = ((pair - low) << 1) | low
    index0 = batch * state_batch_stride + base
    index1 = index0 + (1 << bit_position)

    a_real = tl.load(state_parts + 2 * index0, mask=mask, other=0.0)
    a_imag = tl.load(state_parts + 2 * index0 + 1, mask=mask, other=0.0)
    b_real = tl.load(state_parts + 2 * index1, mask=mask, other=0.0)
    b_imag = tl.load(state_parts + 2 * index1 + 1, mask=mask, other=0.0)

    m00_real = tl.load(matrix_parts)
    m00_imag = tl.load(matrix_parts + 1)
    m01_real = tl.load(matrix_parts + 2)
    m01_imag = tl.load(matrix_parts + 3)
    m10_real = tl.load(matrix_parts + 4)
    m10_imag = tl.load(matrix_parts + 5)
    m11_real = tl.load(matrix_parts + 6)
    m11_imag = tl.load(matrix_parts + 7)
    out0_real = (
        m00_real * a_real - m00_imag * a_imag + m01_real * b_real - m01_imag * b_imag
    )
    out0_imag = (
        m00_real * a_imag + m00_imag * a_real + m01_real * b_imag + m01_imag * b_real
    )
    out1_real = (
        m10_real * a_real - m10_imag * a_imag + m11_real * b_real - m11_imag * b_imag
    )
    out1_imag = (
        m10_real * a_imag + m10_imag * a_real + m11_real * b_imag + m11_imag * b_real
    )
    tl.store(output_parts + 2 * index0, out0_real, mask=mask)
    tl.store(output_parts + 2 * index0 + 1, out0_imag, mask=mask)
    tl.store(output_parts + 2 * index1, out1_real, mask=mask)
    tl.store(output_parts + 2 * index1 + 1, out1_imag, mask=mask)


@jit(do_not_specialize=["first_bit_position", "second_bit_position"])
def _complex64_local_2q_kernel(
    state_parts: tl.tensor,
    matrix_parts: tl.tensor,
    output_parts: tl.tensor,
    group_count: tl.tensor,
    batch_count: tl.tensor,
    state_batch_stride: tl.tensor,
    first_bit_position: tl.tensor,
    second_bit_position: tl.tensor,
    BLOCK_GROUPS: tl.constexpr,  # noqa: N803
) -> None:
    linear = tl.program_id(0) * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
    total_groups = group_count * batch_count
    mask = linear < total_groups
    batch = linear // group_count
    group = linear - batch * group_count

    low_bit = tl.minimum(first_bit_position, second_bit_position)
    high_bit = tl.maximum(first_bit_position, second_bit_position)
    low_mask = (1 << low_bit) - 1
    low = group & low_mask
    with_low_hole = ((group - low) << 1) | low
    high_mask = (1 << high_bit) - 1
    below_high = with_low_hole & high_mask
    base = ((with_low_hole - below_high) << 1) | below_high

    first_stride = 1 << first_bit_position
    second_stride = 1 << second_bit_position
    batch_base = batch * state_batch_stride + base
    index0 = batch_base
    index1 = batch_base + second_stride
    index2 = batch_base + first_stride
    index3 = batch_base + first_stride + second_stride

    value0_real = tl.load(state_parts + 2 * index0, mask=mask, other=0.0)
    value0_imag = tl.load(state_parts + 2 * index0 + 1, mask=mask, other=0.0)
    value1_real = tl.load(state_parts + 2 * index1, mask=mask, other=0.0)
    value1_imag = tl.load(state_parts + 2 * index1 + 1, mask=mask, other=0.0)
    value2_real = tl.load(state_parts + 2 * index2, mask=mask, other=0.0)
    value2_imag = tl.load(state_parts + 2 * index2 + 1, mask=mask, other=0.0)
    value3_real = tl.load(state_parts + 2 * index3, mask=mask, other=0.0)
    value3_imag = tl.load(state_parts + 2 * index3 + 1, mask=mask, other=0.0)
    values_real = (value0_real, value1_real, value2_real, value3_real)
    values_imag = (value0_imag, value1_imag, value2_imag, value3_imag)
    output_indices = (index0, index1, index2, index3)

    for row in tl.static_range(0, 4):
        output_real = tl.zeros((BLOCK_GROUPS,), dtype=tl.float32)
        output_imag = tl.zeros((BLOCK_GROUPS,), dtype=tl.float32)
        for column in tl.static_range(0, 4):
            matrix_offset = 2 * (4 * row + column)
            coefficient_real = tl.load(matrix_parts + matrix_offset)
            coefficient_imag = tl.load(matrix_parts + matrix_offset + 1)
            output_real += (
                coefficient_real * values_real[column]
                - coefficient_imag * values_imag[column]
            )
            output_imag += (
                coefficient_real * values_imag[column]
                + coefficient_imag * values_real[column]
            )
        tl.store(output_parts + 2 * output_indices[row], output_real, mask=mask)
        tl.store(output_parts + 2 * output_indices[row] + 1, output_imag, mask=mask)


@jit(do_not_specialize=["bit_position", "exchanged_bit_value"])
def _complex64_transpose_1q_kernel(
    state_parts: tl.tensor,
    received_parts: tl.tensor,
    matrix_parts: tl.tensor,
    pair_count: tl.tensor,
    batch_count: tl.tensor,
    state_batch_stride: tl.tensor,
    bit_position: tl.tensor,
    exchanged_bit_value: tl.tensor,
    BLOCK_PAIRS: tl.constexpr,  # noqa: N803
) -> None:
    linear = tl.program_id(0) * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS)
    total = pair_count * batch_count
    mask = linear < total
    batch = linear // pair_count
    pair = linear - batch * pair_count
    low_mask = (1 << bit_position) - 1
    low = pair & low_mask
    index0 = batch * state_batch_stride + ((pair - low) << 1) + low
    index1 = index0 + (1 << bit_position)
    retained_index = tl.where(exchanged_bit_value == 0, index1, index0)
    retained_real = tl.load(state_parts + 2 * retained_index, mask=mask, other=0.0)
    retained_imag = tl.load(state_parts + 2 * retained_index + 1, mask=mask, other=0.0)
    remote_real = tl.load(received_parts + 2 * linear, mask=mask, other=0.0)
    remote_imag = tl.load(received_parts + 2 * linear + 1, mask=mask, other=0.0)
    a_real = tl.where(exchanged_bit_value == 0, remote_real, retained_real)
    a_imag = tl.where(exchanged_bit_value == 0, remote_imag, retained_imag)
    b_real = tl.where(exchanged_bit_value == 0, retained_real, remote_real)
    b_imag = tl.where(exchanged_bit_value == 0, retained_imag, remote_imag)

    m00_real = tl.load(matrix_parts)
    m00_imag = tl.load(matrix_parts + 1)
    m01_real = tl.load(matrix_parts + 2)
    m01_imag = tl.load(matrix_parts + 3)
    m10_real = tl.load(matrix_parts + 4)
    m10_imag = tl.load(matrix_parts + 5)
    m11_real = tl.load(matrix_parts + 6)
    m11_imag = tl.load(matrix_parts + 7)
    out0_real = (
        m00_real * a_real - m00_imag * a_imag + m01_real * b_real - m01_imag * b_imag
    )
    out0_imag = (
        m00_real * a_imag + m00_imag * a_real + m01_real * b_imag + m01_imag * b_real
    )
    out1_real = (
        m10_real * a_real - m10_imag * a_imag + m11_real * b_real - m11_imag * b_imag
    )
    out1_imag = (
        m10_real * a_imag + m10_imag * a_real + m11_real * b_imag + m11_imag * b_real
    )
    tl.store(state_parts + 2 * index0, out0_real, mask=mask)
    tl.store(state_parts + 2 * index0 + 1, out0_imag, mask=mask)
    tl.store(state_parts + 2 * index1, out1_real, mask=mask)
    tl.store(state_parts + 2 * index1 + 1, out1_imag, mask=mask)


@jit(do_not_specialize=["bit_position", "compressed_start"])
def _complex64_control_one_pack_kernel(
    state_parts: tl.tensor,
    packed_parts: tl.tensor,
    chunk_count: tl.tensor,
    batch_count: tl.tensor,
    state_batch_stride: tl.tensor,
    bit_position: tl.tensor,
    compressed_start: tl.tensor,
    BLOCK: tl.constexpr,  # noqa: N803
) -> None:
    linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = chunk_count * batch_count
    mask = linear < total
    batch = linear // chunk_count
    compressed = compressed_start + linear - batch * chunk_count
    low_mask = (1 << bit_position) - 1
    low = compressed & low_mask
    state_index = (
        batch * state_batch_stride
        + ((compressed - low) << 1)
        + low
        + (1 << bit_position)
    )
    real = tl.load(state_parts + 2 * state_index, mask=mask, other=0.0)
    imag = tl.load(state_parts + 2 * state_index + 1, mask=mask, other=0.0)
    tl.store(packed_parts + 2 * linear, real, mask=mask)
    tl.store(packed_parts + 2 * linear + 1, imag, mask=mask)


@jit(do_not_specialize=["bit_position", "compressed_start"])
def _complex64_control_one_unpack_kernel(
    packed_parts: tl.tensor,
    output_parts: tl.tensor,
    chunk_count: tl.tensor,
    batch_count: tl.tensor,
    output_batch_stride: tl.tensor,
    bit_position: tl.tensor,
    compressed_start: tl.tensor,
    BLOCK: tl.constexpr,  # noqa: N803
) -> None:
    linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = chunk_count * batch_count
    mask = linear < total
    batch = linear // chunk_count
    compressed = compressed_start + linear - batch * chunk_count
    low_mask = (1 << bit_position) - 1
    low = compressed & low_mask
    output_index = (
        batch * output_batch_stride
        + ((compressed - low) << 1)
        + low
        + (1 << bit_position)
    )
    real = tl.load(packed_parts + 2 * linear, mask=mask, other=0.0)
    imag = tl.load(packed_parts + 2 * linear + 1, mask=mask, other=0.0)
    tl.store(output_parts + 2 * output_index, real, mask=mask)
    tl.store(output_parts + 2 * output_index + 1, imag, mask=mask)


@jit(do_not_specialize=["control_bit_position", "target_bit_position"])
def _complex64_local_cx_kernel(
    state_parts: tl.tensor,
    pair_count: tl.tensor,
    batch_count: tl.tensor,
    state_batch_stride: tl.tensor,
    control_bit_position: tl.tensor,
    target_bit_position: tl.tensor,
    BLOCK_PAIRS: tl.constexpr,  # noqa: N803
) -> None:
    linear = tl.program_id(0) * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS)
    total_pairs = pair_count * batch_count
    valid = linear < total_pairs
    batch = linear // pair_count
    pair = linear - batch * pair_count
    low_mask = (1 << target_bit_position) - 1
    low = pair & low_mask
    index0 = ((pair - low) << 1) | low
    active = valid & (((index0 >> control_bit_position) & 1) == 1)
    index0 = batch * state_batch_stride + index0
    index1 = index0 + (1 << target_bit_position)
    zero_real = tl.load(state_parts + 2 * index0, mask=active, other=0.0)
    zero_imag = tl.load(state_parts + 2 * index0 + 1, mask=active, other=0.0)
    one_real = tl.load(state_parts + 2 * index1, mask=active, other=0.0)
    one_imag = tl.load(state_parts + 2 * index1 + 1, mask=active, other=0.0)
    tl.store(state_parts + 2 * index0, one_real, mask=active)
    tl.store(state_parts + 2 * index0 + 1, one_imag, mask=active)
    tl.store(state_parts + 2 * index1, zero_real, mask=active)
    tl.store(state_parts + 2 * index1 + 1, zero_imag, mask=active)


@jit
def _complex64_local_cx_segment_kernel(
    state_parts: tl.tensor,
    output_parts: tl.tensor,
    control_positions: tl.tensor,
    target_positions: tl.tensor,
    local_count: tl.tensor,
    total_count: tl.tensor,
    SEGMENT_LENGTH: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
) -> None:
    linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = linear < total_count
    batch = linear // local_count
    destination = linear - batch * local_count
    source = destination
    for reverse_step in range(SEGMENT_LENGTH):
        step = SEGMENT_LENGTH - reverse_step - 1
        control = tl.load(control_positions + step)
        target = tl.load(target_positions + step)
        source ^= ((source >> control) & 1) << target
    source += batch * local_count
    value_real = tl.load(state_parts + 2 * source, mask=valid, other=0.0)
    value_imag = tl.load(state_parts + 2 * source + 1, mask=valid, other=0.0)
    tl.store(output_parts + 2 * linear, value_real, mask=valid)
    tl.store(output_parts + 2 * linear + 1, value_imag, mask=valid)


@jit
def _single_qubit_matrix_kernel(
    state_parts: tl.tensor,
    matrix_parts: tl.tensor,
    output_parts: tl.tensor,
    pair_count: tl.tensor,
    pairs_per_batch: tl.constexpr,
    amplitudes_per_batch: tl.constexpr,
    target_mask: tl.constexpr,
    matrix_batch_stride: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    pairs = tl.program_id(0) * block_size + tl.arange(0, block_size)
    valid = pairs < pair_count
    batch = pairs // pairs_per_batch
    local_pair = pairs - batch * pairs_per_batch
    lower = local_pair & (target_mask - 1)
    zero_amplitude = ((local_pair - lower) << 1) | lower
    zero = batch * amplitudes_per_batch + zero_amplitude
    one = zero + target_mask
    real0 = tl.load(state_parts + 2 * zero, mask=valid, other=0.0)
    imag0 = tl.load(state_parts + 2 * zero + 1, mask=valid, other=0.0)
    real1 = tl.load(state_parts + 2 * one, mask=valid, other=0.0)
    imag1 = tl.load(state_parts + 2 * one + 1, mask=valid, other=0.0)
    matrix_base = 2 * batch * matrix_batch_stride
    m00r = tl.load(matrix_parts + matrix_base)
    m00i = tl.load(matrix_parts + matrix_base + 1)
    m01r = tl.load(matrix_parts + matrix_base + 2)
    m01i = tl.load(matrix_parts + matrix_base + 3)
    m10r = tl.load(matrix_parts + matrix_base + 4)
    m10i = tl.load(matrix_parts + matrix_base + 5)
    m11r = tl.load(matrix_parts + matrix_base + 6)
    m11i = tl.load(matrix_parts + matrix_base + 7)
    out0r = m00r * real0 - m00i * imag0 + m01r * real1 - m01i * imag1
    out0i = m00r * imag0 + m00i * real0 + m01r * imag1 + m01i * real1
    out1r = m10r * real0 - m10i * imag0 + m11r * real1 - m11i * imag1
    out1i = m10r * imag0 + m10i * real0 + m11r * imag1 + m11i * real1
    tl.store(output_parts + 2 * zero, out0r, mask=valid)
    tl.store(output_parts + 2 * zero + 1, out0i, mask=valid)
    tl.store(output_parts + 2 * one, out1r, mask=valid)
    tl.store(output_parts + 2 * one + 1, out1i, mask=valid)


@jit
def _single_qubit_matrix_backward_kernel(
    state_parts: tl.tensor,
    gradient_parts: tl.tensor,
    adjoint_parts: tl.tensor,
    state_gradient_parts: tl.tensor,
    partial_parts: tl.tensor,
    pairs_per_batch: tl.constexpr,
    amplitudes_per_batch: tl.constexpr,
    target_mask: tl.constexpr,
    matrix_batch_stride: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    block = tl.program_id(0)
    batch = tl.program_id(1)
    local_pair = block * block_size + tl.arange(0, block_size)
    valid = local_pair < pairs_per_batch
    lower = local_pair & (target_mask - 1)
    zero_amplitude = ((local_pair - lower) << 1) | lower
    zero = batch * amplitudes_per_batch + zero_amplitude
    one = zero + target_mask
    x0r = tl.load(state_parts + 2 * zero, mask=valid, other=0.0)
    x0i = tl.load(state_parts + 2 * zero + 1, mask=valid, other=0.0)
    x1r = tl.load(state_parts + 2 * one, mask=valid, other=0.0)
    x1i = tl.load(state_parts + 2 * one + 1, mask=valid, other=0.0)
    g0r = tl.load(gradient_parts + 2 * zero, mask=valid, other=0.0)
    g0i = tl.load(gradient_parts + 2 * zero + 1, mask=valid, other=0.0)
    g1r = tl.load(gradient_parts + 2 * one, mask=valid, other=0.0)
    g1i = tl.load(gradient_parts + 2 * one + 1, mask=valid, other=0.0)
    base = 2 * batch * matrix_batch_stride
    a00r = tl.load(adjoint_parts + base)
    a00i = tl.load(adjoint_parts + base + 1)
    a01r = tl.load(adjoint_parts + base + 2)
    a01i = tl.load(adjoint_parts + base + 3)
    a10r = tl.load(adjoint_parts + base + 4)
    a10i = tl.load(adjoint_parts + base + 5)
    a11r = tl.load(adjoint_parts + base + 6)
    a11i = tl.load(adjoint_parts + base + 7)
    dx0r = a00r * g0r - a00i * g0i + a01r * g1r - a01i * g1i
    dx0i = a00r * g0i + a00i * g0r + a01r * g1i + a01i * g1r
    dx1r = a10r * g0r - a10i * g0i + a11r * g1r - a11i * g1i
    dx1i = a10r * g0i + a10i * g0r + a11r * g1i + a11i * g1r
    tl.store(state_gradient_parts + 2 * zero, dx0r, mask=valid)
    tl.store(state_gradient_parts + 2 * zero + 1, dx0i, mask=valid)
    tl.store(state_gradient_parts + 2 * one, dx1r, mask=valid)
    tl.store(state_gradient_parts + 2 * one + 1, dx1i, mask=valid)
    partial = 8 * batch
    tl.atomic_add(partial_parts + partial, tl.sum(g0r * x0r + g0i * x0i))
    tl.atomic_add(partial_parts + partial + 1, tl.sum(g0i * x0r - g0r * x0i))
    tl.atomic_add(partial_parts + partial + 2, tl.sum(g0r * x1r + g0i * x1i))
    tl.atomic_add(partial_parts + partial + 3, tl.sum(g0i * x1r - g0r * x1i))
    tl.atomic_add(partial_parts + partial + 4, tl.sum(g1r * x0r + g1i * x0i))
    tl.atomic_add(partial_parts + partial + 5, tl.sum(g1i * x0r - g1r * x0i))
    tl.atomic_add(partial_parts + partial + 6, tl.sum(g1r * x1r + g1i * x1i))
    tl.atomic_add(partial_parts + partial + 7, tl.sum(g1i * x1r - g1r * x1i))


@jit
def _cx_sequence_kernel(
    state_parts: tl.tensor,
    output_parts: tl.tensor,
    control_masks: tl.tensor,
    target_masks: tl.tensor,
    element_count: tl.tensor,
    amplitudes_per_batch: tl.constexpr,
    sequence_length: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    valid = offsets < element_count
    batch = offsets // amplitudes_per_batch
    source_amplitude = offsets - batch * amplitudes_per_batch
    for reverse_index in tl.static_range(0, sequence_length):
        index = sequence_length - reverse_index - 1
        control_mask = tl.load(control_masks + index)
        target_mask = tl.load(target_masks + index)
        source_amplitude = tl.where(
            (source_amplitude & control_mask) != 0,
            source_amplitude ^ target_mask,
            source_amplitude,
        )
    source = batch * amplitudes_per_batch + source_amplitude
    real = tl.load(state_parts + 2 * source, mask=valid, other=0.0)
    imag = tl.load(state_parts + 2 * source + 1, mask=valid, other=0.0)
    tl.store(output_parts + 2 * offsets, real, mask=valid)
    tl.store(output_parts + 2 * offsets + 1, imag, mask=valid)


@jit
def _ry_rz_pair_kernel(
    state_parts: tl.tensor,
    ry_angles: tl.tensor,
    rz_angles: tl.tensor,
    output_parts: tl.tensor,
    pair_count: tl.tensor,
    pairs_per_batch: tl.constexpr,
    amplitudes_per_batch: tl.constexpr,
    target_mask: tl.constexpr,
    angle_batch_stride: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    pairs = tl.program_id(0) * block_size + tl.arange(0, block_size)
    valid = pairs < pair_count
    batch = pairs // pairs_per_batch
    local_pair = pairs - batch * pairs_per_batch
    lower = local_pair & (target_mask - 1)
    zero_amplitude = ((local_pair - lower) << 1) | lower
    zero = batch * amplitudes_per_batch + zero_amplitude
    one = zero + target_mask
    real0 = tl.load(state_parts + 2 * zero, mask=valid, other=0.0)
    imag0 = tl.load(state_parts + 2 * zero + 1, mask=valid, other=0.0)
    real1 = tl.load(state_parts + 2 * one, mask=valid, other=0.0)
    imag1 = tl.load(state_parts + 2 * one + 1, mask=valid, other=0.0)
    half_ry = 0.5 * tl.load(ry_angles + batch * angle_batch_stride)
    sin_ry, cos_ry = tl.sin(half_ry), tl.cos(half_ry)
    next_real0 = cos_ry * real0 - sin_ry * real1
    next_imag0 = cos_ry * imag0 - sin_ry * imag1
    next_real1 = sin_ry * real0 + cos_ry * real1
    next_imag1 = sin_ry * imag0 + cos_ry * imag1
    half_rz = 0.5 * tl.load(rz_angles + batch * angle_batch_stride)
    sin_rz, cos_rz = tl.sin(half_rz), tl.cos(half_rz)
    real0 = cos_rz * next_real0 + sin_rz * next_imag0
    imag0 = cos_rz * next_imag0 - sin_rz * next_real0
    real1 = cos_rz * next_real1 - sin_rz * next_imag1
    imag1 = cos_rz * next_imag1 + sin_rz * next_real1
    tl.store(output_parts + 2 * zero, real0, mask=valid)
    tl.store(output_parts + 2 * zero + 1, imag0, mask=valid)
    tl.store(output_parts + 2 * one, real1, mask=valid)
    tl.store(output_parts + 2 * one + 1, imag1, mask=valid)
