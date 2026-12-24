"""Strassen transforms and dispatch predicates for complex BMM."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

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


def _strassen_complex128_enabled(
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
    dtype: torch.dtype,
    device_memory: int | None = None,
) -> bool:
    """Use one level of Strassen only where it amortizes transform traffic."""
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
    # Inputs, transformed operands, products and output peak near 132*n^2
    # bytes.  Keep half of device memory available for surrounding tensors.
    if device_memory is not None and 132 * rows * rows > device_memory // 2:
        return False
    return True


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


def _strassen_complex_product(
    left: torch.Tensor,
    right: torch.Tensor,
    launch_contiguous: Callable[..., None],
) -> torch.Tensor:
    """Evaluate one level of Strassen around the fused 3M kernel."""
    n = left.shape[-1]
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
