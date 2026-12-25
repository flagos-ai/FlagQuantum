"""Batched tiny contiguous complex contractions for wavefront replay."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["batch", "rows", "cols", "reduction"])
def _batched_narrow_product(
    lhs: tl.tensor,
    rhs: tl.tensor,
    out: tl.tensor,
    batch: tl.tensor,
    rows: tl.tensor,
    cols: tl.tensor,
    reduction: tl.tensor,
    block: tl.constexpr,
    fixed: tl.constexpr,
) -> None:
    index = tl.program_id(0) * block + tl.arange(0, block)
    output_per_batch = rows * cols
    valid = index < batch * output_per_batch
    b = index // output_per_batch
    local = index - b * output_per_batch
    row = local // cols
    col = local - row * cols
    left_base = (b * rows + row) * reduction
    right_base = b * reduction * cols + col
    real = tl.zeros((block,), lhs.dtype.element_ty)
    imag = tl.zeros((block,), lhs.dtype.element_ty)
    for k in tl.range(
        fixed if fixed else reduction, loop_unroll_factor=fixed if fixed else 1
    ):
        ia = 2 * (left_base + k)
        ib = 2 * (right_base + k * cols)
        ar = tl.load(lhs + ia, valid, 0.0)
        ai = tl.load(lhs + ia + 1, valid, 0.0)
        br = tl.load(rhs + ib, valid, 0.0)
        bi = tl.load(rhs + ib + 1, valid, 0.0)
        real += ar * br - ai * bi
        imag += ar * bi + ai * br
    tl.store(out + 2 * index, real, valid)
    tl.store(out + 2 * index + 1, imag, valid)


def launch_batched_narrow_product(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
) -> None:
    """Launch one kernel over ``batch`` contiguous complex matrices."""
    outputs = batch * rows * cols
    block = 32 if outputs <= 32 else min(256, triton.next_power_of_2(outputs))
    fixed = 2 if reduction == 2 else 0
    _batched_narrow_product[(triton.cdiv(outputs, block),)](
        lhs,
        rhs,
        out,
        batch,
        rows,
        cols,
        reduction,
        block=block,
        fixed=fixed,
        num_warps=block // 32,
    )
