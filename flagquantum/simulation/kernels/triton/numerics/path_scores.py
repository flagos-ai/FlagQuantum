"""Reduce packed contraction metrics into exact integer path scores."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _reduce_paths(
    metrics: tl.tensor,
    scores: tl.tensor,
    width: tl.tensor,
    block: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    base = metrics + row * 2 * width
    lanes = tl.arange(0, block)
    peak = tl.full((block,), 0, tl.int64)
    cost = tl.full((block,), 0, tl.int64)
    writes = tl.full((block,), 0, tl.int64)
    for tile in range(tl.cdiv(width, block)):
        offset = tile * block + lanes
        valid = offset < width
        sizes = tl.load(base + offset, mask=valid, other=0).to(tl.int64)
        peak = tl.maximum(peak, sizes)
        writes += sizes
        cost += tl.load(base + width + offset, mask=valid, other=0).to(tl.int64)
    tl.store(scores + row * 3, tl.max(peak, axis=0))
    tl.store(scores + row * 3 + 1, tl.sum(cost, axis=0))
    tl.store(scores + row * 3 + 2, tl.sum(writes, axis=0))


def reduce_paths(metrics: torch.Tensor) -> torch.Tensor:
    """Reduce prevalidated nonnegative, sum-safe [path, size/cost, step] data."""
    if (
        not metrics.is_cuda
        or metrics.dtype not in (torch.int32, torch.int64)
        or not metrics.is_contiguous()
        or metrics.ndim != 3
        or metrics.shape[1] != 2
    ):
        raise ValueError(
            "expected contiguous CUDA int32 or int64 metrics of shape (paths, 2, steps)"
        )
    rows, _, width = metrics.shape
    if not rows or not width:
        return metrics.new_zeros((rows, 3), dtype=torch.int64)
    result = metrics.new_empty((rows, 3), dtype=torch.int64)
    with torch.accelerator.device_index(metrics.device.index):
        _reduce_paths[(rows,)](metrics, result, width, block=256)
    return result
