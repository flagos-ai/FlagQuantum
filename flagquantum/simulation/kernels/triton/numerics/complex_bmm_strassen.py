"""Strassen transforms and dispatch predicates for complex BMM."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .complex_bmm_three_m import _launch_three_m_grouped_complex128

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _strassen_prepare_complex128(
    source: tl.tensor,
    out1: tl.tensor,
    out2: tl.tensor,
    out3: tl.tensor,
    out4: tl.tensor,
    out5: tl.tensor,
    n: tl.constexpr,
    side: tl.constexpr,
    block_elements: tl.constexpr,
) -> None:
    """Materialize the five non-view Strassen operand combinations."""
    half = n // 2
    index = tl.program_id(0) * block_elements + tl.arange(0, block_elements)
    mask = index < half * half
    row = index // half
    column = index % half
    pair = tl.arange(0, 2)
    source_index = 2 * (row[:, None] * n + column[:, None]) + pair[None, :]
    source_offsets = tl.where(mask[:, None], source_index, 0)
    x11 = tl.load(source + source_offsets)
    x12 = tl.load(source + source_offsets + 2 * half)
    x21 = tl.load(source + source_offsets + 2 * half * n)
    x22 = tl.load(source + source_offsets + 2 * half * n + 2 * half)
    destination = 2 * index[:, None] + pair[None, :]
    destination = tl.where(mask[:, None], destination, 0)
    if side == 0:
        tl.store(out1 + destination, x11 + x22, mask=mask[:, None])
        tl.store(out2 + destination, x21 + x22, mask=mask[:, None])
        tl.store(out3 + destination, x11 + x12, mask=mask[:, None])
        tl.store(out4 + destination, x21 - x11, mask=mask[:, None])
        tl.store(out5 + destination, x12 - x22, mask=mask[:, None])
    else:
        tl.store(out1 + destination, x11 + x22, mask=mask[:, None])
        tl.store(out2 + destination, x12 - x22, mask=mask[:, None])
        tl.store(out3 + destination, x21 - x11, mask=mask[:, None])
        tl.store(out4 + destination, x11 + x12, mask=mask[:, None])
        tl.store(out5 + destination, x21 + x22, mask=mask[:, None])


@jit
def _strassen_combine_complex128(
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    m5: tl.tensor,
    m6: tl.tensor,
    m7: tl.tensor,
    out: tl.tensor,
    n: tl.constexpr,
    block_elements: tl.constexpr,
) -> None:
    """Combine the seven products and scatter all four output quadrants."""
    half = n // 2
    index = tl.program_id(0) * block_elements + tl.arange(0, block_elements)
    mask = index < half * half
    row = index // half
    column = index % half
    pair = tl.arange(0, 2)
    offsets = tl.where(mask[:, None], 2 * index[:, None] + pair[None, :], 0)
    a = tl.load(m1 + offsets)
    b = tl.load(m2 + offsets)
    c = tl.load(m3 + offsets)
    d = tl.load(m4 + offsets)
    e = tl.load(m5 + offsets)
    f = tl.load(m6 + offsets)
    g = tl.load(m7 + offsets)
    top_left = a + d - e + g
    top_right = c + e
    bottom_left = b + d
    bottom_right = a - b + c + f
    top_destination = tl.where(
        mask[:, None], 2 * (row * n + column)[:, None] + pair[None, :], 0
    )
    top_right_destination = tl.where(
        mask[:, None],
        2 * (row * n + column + half)[:, None] + pair[None, :],
        0,
    )
    bottom_destination = tl.where(
        mask[:, None],
        2 * ((row + half) * n + column)[:, None] + pair[None, :],
        0,
    )
    bottom_right_destination = tl.where(
        mask[:, None],
        2 * ((row + half) * n + column + half)[:, None] + pair[None, :],
        0,
    )
    tl.store(out + top_destination, top_left, mask=mask[:, None])
    tl.store(out + top_right_destination, top_right, mask=mask[:, None])
    tl.store(out + bottom_destination, bottom_left, mask=mask[:, None])
    tl.store(out + bottom_right_destination, bottom_right, mask=mask[:, None])


@jit
def _strassen_pack_top(
    t11: tl.tensor,
    t12: tl.tensor,
    t21: tl.tensor,
    t22: tl.tensor,
    packed_out: tl.tensor,
    slot_base: tl.constexpr,
    dest: tl.tensor,
    mask: tl.tensor,
    side: tl.constexpr,
    inner: tl.constexpr,
) -> None:
    """Pack the seven inner products of one top-level Strassen tile.

    The slot order matches the historical two-list representation exactly.
    Both transformed operands and their two diagonal boundary blocks are
    written directly into the contiguous 49-matrix buffer consumed by the
    grouped three-product kernel.
    """
    plane: tl.constexpr = 2 * inner * inner
    if side == 0:
        tl.store(
            packed_out + (slot_base + 0) * plane + dest,
            t11 + t22,
            mask=mask[:, None],
        )
        tl.store(
            packed_out + (slot_base + 1) * plane + dest,
            t21 + t22,
            mask=mask[:, None],
        )
        tl.store(
            packed_out + (slot_base + 2) * plane + dest,
            t11,
            mask=mask[:, None],
        )
        tl.store(
            packed_out + (slot_base + 3) * plane + dest,
            t22,
            mask=mask[:, None],
        )
        tl.store(
            packed_out + (slot_base + 4) * plane + dest,
            t11 + t12,
            mask=mask[:, None],
        )
        tl.store(
            packed_out + (slot_base + 5) * plane + dest,
            t21 - t11,
            mask=mask[:, None],
        )
        tl.store(
            packed_out + (slot_base + 6) * plane + dest,
            t12 - t22,
            mask=mask[:, None],
        )
    else:
        tl.store(
            packed_out + (slot_base + 0) * plane + dest,
            t11 + t22,
            mask=mask[:, None],
        )
        tl.store(
            packed_out + (slot_base + 1) * plane + dest,
            t11,
            mask=mask[:, None],
        )
        tl.store(
            packed_out + (slot_base + 2) * plane + dest,
            t12 - t22,
            mask=mask[:, None],
        )
        tl.store(
            packed_out + (slot_base + 3) * plane + dest,
            t21 - t11,
            mask=mask[:, None],
        )
        tl.store(
            packed_out + (slot_base + 4) * plane + dest,
            t22,
            mask=mask[:, None],
        )
        tl.store(
            packed_out + (slot_base + 5) * plane + dest,
            t11 + t12,
            mask=mask[:, None],
        )
        tl.store(
            packed_out + (slot_base + 6) * plane + dest,
            t21 + t22,
            mask=mask[:, None],
        )


@jit
def _strassen_two_level_prepare_complex128(
    source: tl.tensor,
    packed_out: tl.tensor,
    n: tl.constexpr,
    side: tl.constexpr,
    block_elements: tl.constexpr,
) -> None:
    """Read an N^2 operand once and pack all two-level Strassen tiles.

    The 4x4 grid of N/4 blocks feeds two nested Strassen levels.  Each of the
    seven top-level operands emits five inner combinations and its two
    diagonal blocks directly into the 49 product slots of ``packed_out``.
    Fusing both prepare levels avoids materializing the 7 x (N/2)^2
    intermediates and reads the original operand only once.
    """
    inner: tl.constexpr = n // 4
    full: tl.constexpr = n
    total: tl.constexpr = inner * inner
    index = tl.program_id(0) * block_elements + tl.arange(0, block_elements)
    mask = index < total
    row = index // inner
    column = index % inner
    pair = tl.arange(0, 2)
    base = 2 * (row[:, None] * full + column[:, None]) + pair[None, :]
    row_step: tl.constexpr = 2 * inner * full
    col_step: tl.constexpr = 2 * inner
    o00 = tl.load(source + base, mask=mask[:, None], other=0.0)
    o01 = tl.load(source + base + col_step, mask=mask[:, None], other=0.0)
    o02 = tl.load(source + base + 2 * col_step, mask=mask[:, None], other=0.0)
    o03 = tl.load(source + base + 3 * col_step, mask=mask[:, None], other=0.0)
    o10 = tl.load(source + base + row_step, mask=mask[:, None], other=0.0)
    o11 = tl.load(source + base + row_step + col_step, mask=mask[:, None], other=0.0)
    o12 = tl.load(
        source + base + row_step + 2 * col_step,
        mask=mask[:, None],
        other=0.0,
    )
    o13 = tl.load(
        source + base + row_step + 3 * col_step,
        mask=mask[:, None],
        other=0.0,
    )
    o20 = tl.load(source + base + 2 * row_step, mask=mask[:, None], other=0.0)
    o21 = tl.load(
        source + base + 2 * row_step + col_step,
        mask=mask[:, None],
        other=0.0,
    )
    o22 = tl.load(
        source + base + 2 * row_step + 2 * col_step,
        mask=mask[:, None],
        other=0.0,
    )
    o23 = tl.load(
        source + base + 2 * row_step + 3 * col_step,
        mask=mask[:, None],
        other=0.0,
    )
    o30 = tl.load(source + base + 3 * row_step, mask=mask[:, None], other=0.0)
    o31 = tl.load(
        source + base + 3 * row_step + col_step,
        mask=mask[:, None],
        other=0.0,
    )
    o32 = tl.load(
        source + base + 3 * row_step + 2 * col_step,
        mask=mask[:, None],
        other=0.0,
    )
    o33 = tl.load(
        source + base + 3 * row_step + 3 * col_step,
        mask=mask[:, None],
        other=0.0,
    )

    dest = 2 * index[:, None] + pair[None, :]

    s_a11 = o00 + o22
    s_a12 = o01 + o23
    s_a21 = o10 + o32
    s_a22 = o11 + o33
    s_b11 = o20 + o22
    s_b12 = o21 + o23
    s_b21 = o30 + o32
    s_b22 = o31 + o33
    s_c11 = o00 + o02
    s_c12 = o01 + o03
    s_c21 = o10 + o12
    s_c22 = o11 + o13
    s_d11 = o20 - o00
    s_d12 = o21 - o01
    s_d21 = o30 - o10
    s_d22 = o31 - o11
    s_e11 = o02 - o22
    s_e12 = o03 - o23
    s_e21 = o12 - o32
    s_e22 = o13 - o33

    if side == 0:
        # Top operands: [sA, sB, Q11, Q22, sC, sD, sE].
        _strassen_pack_top(
            s_a11, s_a12, s_a21, s_a22, packed_out, 0, dest, mask, side, inner
        )
        _strassen_pack_top(
            s_b11, s_b12, s_b21, s_b22, packed_out, 7, dest, mask, side, inner
        )
        _strassen_pack_top(o00, o01, o10, o11, packed_out, 14, dest, mask, side, inner)
        _strassen_pack_top(o22, o23, o32, o33, packed_out, 21, dest, mask, side, inner)
        _strassen_pack_top(
            s_c11, s_c12, s_c21, s_c22, packed_out, 28, dest, mask, side, inner
        )
        _strassen_pack_top(
            s_d11, s_d12, s_d21, s_d22, packed_out, 35, dest, mask, side, inner
        )
        _strassen_pack_top(
            s_e11, s_e12, s_e21, s_e22, packed_out, 42, dest, mask, side, inner
        )
    else:
        # Top operands: [sA, Q11, sE, sD, Q22, sC, sB].
        _strassen_pack_top(
            s_a11, s_a12, s_a21, s_a22, packed_out, 0, dest, mask, side, inner
        )
        _strassen_pack_top(o00, o01, o10, o11, packed_out, 7, dest, mask, side, inner)
        _strassen_pack_top(
            s_e11, s_e12, s_e21, s_e22, packed_out, 14, dest, mask, side, inner
        )
        _strassen_pack_top(
            s_d11, s_d12, s_d21, s_d22, packed_out, 21, dest, mask, side, inner
        )
        _strassen_pack_top(o22, o23, o32, o33, packed_out, 28, dest, mask, side, inner)
        _strassen_pack_top(
            s_c11, s_c12, s_c21, s_c22, packed_out, 35, dest, mask, side, inner
        )
        _strassen_pack_top(
            s_b11, s_b12, s_b21, s_b22, packed_out, 42, dest, mask, side, inner
        )


@jit
def _strassen_load_four_products(
    m_all: tl.tensor,
    base: tl.constexpr,
    dest: tl.tensor,
    mask: tl.tensor,
    inner: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Combine seven inner products into the four quadrants of one block."""
    plane: tl.constexpr = 2 * inner * inner
    m0 = tl.load(m_all + base + 0 * plane + dest, mask=mask[:, None], other=0.0)
    m1 = tl.load(m_all + base + 1 * plane + dest, mask=mask[:, None], other=0.0)
    m2 = tl.load(m_all + base + 2 * plane + dest, mask=mask[:, None], other=0.0)
    m3 = tl.load(m_all + base + 3 * plane + dest, mask=mask[:, None], other=0.0)
    m4 = tl.load(m_all + base + 4 * plane + dest, mask=mask[:, None], other=0.0)
    m5 = tl.load(m_all + base + 5 * plane + dest, mask=mask[:, None], other=0.0)
    m6 = tl.load(m_all + base + 6 * plane + dest, mask=mask[:, None], other=0.0)
    p00 = m0 + m3 - m4 + m6
    p01 = m2 + m4
    p10 = m1 + m3
    p11 = m0 - m1 + m2 + m5
    return p00, p01, p10, p11


@jit
def _strassen_two_level_combine_complex128(
    m_all: tl.tensor,
    out: tl.tensor,
    n: tl.constexpr,
    block_elements: tl.constexpr,
) -> None:
    """Compose both Strassen combines in one pass over the 49 products.

    Each of the seven top-level products is the Strassen combination of seven
    inner products.  ``m_all`` holds the 49 products contiguously in top-major
    order.  The final 16 quadrant accumulators are written directly to the
    N x N output, so the seven intermediate (N/2) products never exist.
    """
    inner: tl.constexpr = n // 4
    full: tl.constexpr = n
    pair_per_matrix: tl.constexpr = 2 * inner * inner
    total: tl.constexpr = inner * inner
    index = tl.program_id(0) * block_elements + tl.arange(0, block_elements)
    mask = index < total
    row = index // inner
    column = index % inner
    pair = tl.arange(0, 2)
    dest = 2 * index[:, None] + pair[None, :]
    z = tl.zeros((block_elements, 2), dtype=tl.float64)
    acc00 = z
    acc01 = z
    acc02 = z
    acc03 = z
    acc10 = z
    acc11 = z
    acc12 = z
    acc13 = z
    acc20 = z
    acc21 = z
    acc22 = z
    acc23 = z
    acc30 = z
    acc31 = z
    acc32 = z
    acc33 = z

    p00, p01, p10, p11 = _strassen_load_four_products(
        m_all, 0 * 7 * pair_per_matrix, dest, mask, inner
    )
    acc00 = acc00 + p00
    acc01 = acc01 + p01
    acc10 = acc10 + p10
    acc11 = acc11 + p11
    acc22 = acc22 + p00
    acc23 = acc23 + p01
    acc32 = acc32 + p10
    acc33 = acc33 + p11

    p00, p01, p10, p11 = _strassen_load_four_products(
        m_all, 1 * 7 * pair_per_matrix, dest, mask, inner
    )
    acc20 = acc20 + p00
    acc21 = acc21 + p01
    acc30 = acc30 + p10
    acc31 = acc31 + p11
    acc22 = acc22 - p00
    acc23 = acc23 - p01
    acc32 = acc32 - p10
    acc33 = acc33 - p11

    p00, p01, p10, p11 = _strassen_load_four_products(
        m_all, 2 * 7 * pair_per_matrix, dest, mask, inner
    )
    acc02 = acc02 + p00
    acc03 = acc03 + p01
    acc12 = acc12 + p10
    acc13 = acc13 + p11
    acc22 = acc22 + p00
    acc23 = acc23 + p01
    acc32 = acc32 + p10
    acc33 = acc33 + p11

    p00, p01, p10, p11 = _strassen_load_four_products(
        m_all, 3 * 7 * pair_per_matrix, dest, mask, inner
    )
    acc00 = acc00 + p00
    acc01 = acc01 + p01
    acc10 = acc10 + p10
    acc11 = acc11 + p11
    acc20 = acc20 + p00
    acc21 = acc21 + p01
    acc30 = acc30 + p10
    acc31 = acc31 + p11

    p00, p01, p10, p11 = _strassen_load_four_products(
        m_all, 4 * 7 * pair_per_matrix, dest, mask, inner
    )
    acc00 = acc00 - p00
    acc01 = acc01 - p01
    acc10 = acc10 - p10
    acc11 = acc11 - p11
    acc02 = acc02 + p00
    acc03 = acc03 + p01
    acc12 = acc12 + p10
    acc13 = acc13 + p11

    p00, p01, p10, p11 = _strassen_load_four_products(
        m_all, 5 * 7 * pair_per_matrix, dest, mask, inner
    )
    acc22 = acc22 + p00
    acc23 = acc23 + p01
    acc32 = acc32 + p10
    acc33 = acc33 + p11

    p00, p01, p10, p11 = _strassen_load_four_products(
        m_all, 6 * 7 * pair_per_matrix, dest, mask, inner
    )
    acc00 = acc00 + p00
    acc01 = acc01 + p01
    acc10 = acc10 + p10
    acc11 = acc11 + p11

    out_base = 2 * (row[:, None] * full + column[:, None]) + pair[None, :]
    row_offset: tl.constexpr = 2 * inner * full
    col_offset: tl.constexpr = 2 * inner
    tl.store(
        out + out_base + 0 * row_offset + 0 * col_offset,
        acc00,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 0 * row_offset + 1 * col_offset,
        acc01,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 0 * row_offset + 2 * col_offset,
        acc02,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 0 * row_offset + 3 * col_offset,
        acc03,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 1 * row_offset + 0 * col_offset,
        acc10,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 1 * row_offset + 1 * col_offset,
        acc11,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 1 * row_offset + 2 * col_offset,
        acc12,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 1 * row_offset + 3 * col_offset,
        acc13,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 2 * row_offset + 0 * col_offset,
        acc20,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 2 * row_offset + 1 * col_offset,
        acc21,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 2 * row_offset + 2 * col_offset,
        acc22,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 2 * row_offset + 3 * col_offset,
        acc23,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 3 * row_offset + 0 * col_offset,
        acc30,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 3 * row_offset + 1 * col_offset,
        acc31,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 3 * row_offset + 2 * col_offset,
        acc32,
        mask=mask[:, None],
    )
    tl.store(
        out + out_base + 3 * row_offset + 3 * col_offset,
        acc33,
        mask=mask[:, None],
    )


def _strassen_complex128_enabled(
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
    dtype: torch.dtype,
    device_memory: int | None = None,
) -> bool:
    """Return whether an FP64 square product is eligible for Strassen."""
    if (
        dtype != torch.complex128
        or batch != 1
        or rows != cols
        or rows != reduction
        or rows < 4096
        or rows > 8192
        or rows % 256 != 0
    ):
        return False
    # Inputs, transformed operands, products and output peak near 192*n^2
    # bytes when the two-level schedule is selected.  Keep half of device
    # memory available for surrounding tensors and leave allocator headroom.
    if device_memory is not None and 192 * rows * rows > device_memory // 2:
        return False
    return True


_STRASSEN_TWO_LEVEL_SIZES = frozenset(
    {
        4096,
        4608,
        4864,
        5120,
        5632,
        5888,
        6144,
        6400,
        6656,
        6912,
        7168,
        7424,
        7680,
        7936,
        8192,
    }
)


def _strassen_complex128_two_level_enabled(rows: int) -> bool:
    """Select fused two-level Strassen only at sizes that robustly win.

    A full 4096--8192 sweep on A800 found two eligible sizes where the extra
    transform traffic does not pay off: 4352 regresses in every paired sample,
    while 5376 is within measurement noise.  Those sizes remain on the
    one-level Strassen path.
    """
    return rows in _STRASSEN_TWO_LEVEL_SIZES


def _strassen_complex64_enabled(
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
    dtype: torch.dtype,
    device_memory: int | None = None,
) -> bool:
    """Use one level of Strassen for large FP32 products only.

    Direct paired measurements on A800 show the transform traffic outweighs
    the saved product at 2048.  The crossover is 4096 and above.
    """
    if (
        dtype != torch.complex64
        or batch != 1
        or rows != cols
        or rows != reduction
        or rows < 4096
        or rows > 8192
        or rows % 256 != 0
    ):
        return False
    # FP32 complex tensors use half the bytes of FP64, so the same traffic
    # model peaks near 66*n^2 bytes.
    if device_memory is not None and 66 * rows * rows > device_memory // 2:
        return False
    return True


_STRASSEN_TWO_LEVEL_BLOCK = 128


def _strassen_two_level_complex_product(
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Evaluate fused two-level Strassen for eligible FP64 square products.

    The 4x4 blocks of size N/4 feed 49 fused three-product contractions.  One
    prepare kernel per operand packs all 49 inner operands directly, one
    grouped three-product launch evaluates every inner product, and one
    combine kernel writes the N x N output.  The caller restricts this
    schedule to the sizes in ``_STRASSEN_TWO_LEVEL_SIZES`` that won
    consistently across a full paired sweep on A800.
    """
    n = left.shape[-1]
    inner = n // 4
    block = _STRASSEN_TWO_LEVEL_BLOCK
    grid = (triton.cdiv(inner * inner, block),)
    packed = [
        torch.empty((49, inner, inner), dtype=left.dtype, device=left.device)
        for _ in range(2)
    ]
    m_all = torch.empty((49, inner, inner), dtype=left.dtype, device=left.device)

    for side, operand in enumerate((left, right)):
        _strassen_two_level_prepare_complex128[grid](
            torch.view_as_real(operand),
            torch.view_as_real(packed[side]),
            n=n,
            side=side,
            block_elements=block,
            num_warps=4,
        )

    _launch_three_m_grouped_complex128(packed[0], packed[1], m_all, inner)

    output = torch.empty_like(left)
    _strassen_two_level_combine_complex128[grid](
        torch.view_as_real(m_all),
        torch.view_as_real(output),
        n=n,
        block_elements=block,
        num_warps=4,
    )
    return output


def _strassen_complex_product(
    left: torch.Tensor,
    right: torch.Tensor,
    launch_contiguous: Callable[..., None],
) -> torch.Tensor:
    """Evaluate Strassen around the fused 3M kernel."""
    n = left.shape[-1]
    if left.dtype == torch.complex128 and _strassen_complex128_two_level_enabled(n):
        return _strassen_two_level_complex_product(left, right)
    half = n // 2
    block_elements = 512
    grid = (triton.cdiv(half * half, block_elements),)
    prepared: list[list[torch.Tensor]] = []
    for side, operand in enumerate((left, right)):
        transformed = [
            torch.empty((1, half, half), dtype=operand.dtype, device=operand.device)
            for _ in range(5)
        ]
        _strassen_prepare_complex128[grid](
            torch.view_as_real(operand),
            *(torch.view_as_real(item) for item in transformed),
            n=n,
            side=side,
            block_elements=block_elements,
            num_warps=4,
        )
        top_left = operand[:, :half, :half]
        bottom_right = operand[:, half:, half:]
        if side == 0:
            prepared.append(
                [
                    transformed[0],
                    transformed[1],
                    top_left,
                    bottom_right,
                    transformed[2],
                    transformed[3],
                    transformed[4],
                ]
            )
        else:
            prepared.append(
                [
                    transformed[0],
                    top_left,
                    transformed[1],
                    transformed[2],
                    bottom_right,
                    transformed[3],
                    transformed[4],
                ]
            )
    products = []
    for left_part, right_part in zip(prepared[0], prepared[1], strict=True):
        product = torch.empty((1, half, half), dtype=left.dtype, device=left.device)
        launch_contiguous(left_part, right_part, product, half, half, half)
        products.append(product)
    del prepared
    output = torch.empty_like(left)
    _strassen_combine_complex128[grid](
        *(torch.view_as_real(item).reshape(-1) for item in products),
        torch.view_as_real(output),
        n=n,
        block_elements=block_elements,
        num_warps=4,
    )
    return output
