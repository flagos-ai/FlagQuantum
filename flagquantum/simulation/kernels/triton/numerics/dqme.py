"""Owned-row complex reduction for a single DQME interaction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    jit = triton.jit


@jit
def _accumulate(
    out: tl.tensor,
    left: tl.tensor,
    right: tl.tensor,
    offsets: tl.tensor,
    sources: tl.tensor,
    weights: tl.tensor,
    width: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = 2 * tl.arange(0, width)
    dest = 2 * row * width + columns
    re = tl.load(out + dest)
    im = tl.load(out + dest + 1)
    start = tl.load(offsets + row)
    stop = tl.load(offsets + row + 1)
    for i in range(start, stop):
        src = tl.load(sources + i)
        k = 2 * src * width + columns
        a = tl.load(weights + 4 * i)
        b = tl.load(weights + 4 * i + 1)
        c = tl.load(weights + 4 * i + 2)
        d = tl.load(weights + 4 * i + 3)
        x = tl.load(left + k)
        y = tl.load(left + k + 1)
        u = tl.load(right + k)
        v = tl.load(right + k + 1)
        re += a * x - b * y + c * u - d * v
        im += a * y + b * x + c * v + d * u
    tl.store(out + dest, re)
    tl.store(out + dest + 1, im)


def accumulate(
    out: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    offsets: torch.Tensor,
    sources: torch.Tensor,
    weights: torch.Tensor,
) -> None:
    """Update a fresh contiguous derivative buffer, one warp per owned block."""
    _accumulate[(len(out),)](
        torch.view_as_real(out),
        torch.view_as_real(left.contiguous()),
        torch.view_as_real(right.contiguous()),
        offsets,
        sources,
        torch.view_as_real(weights),
        out.size(-1),
        num_warps=1,
    )
