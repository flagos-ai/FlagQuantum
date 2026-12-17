"""Optional CUDA check update for contiguous check-major BP messages."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

from flagquantum.compute.local.pytorch import cuda_device_context


class _Kernel(Protocol):
    """A Triton kernel launched by indexing its execution grid."""

    def __getitem__(self, grid: Any, /) -> Callable[..., Any]: ...


_jit = cast(Callable[[Callable[..., Any]], _Kernel], triton.jit)


@_jit
def _exclude(
    tangent: tl.tensor,
    signs: tl.tensor,
    logs: tl.tensor,
    offsets: tl.tensor,
    output: tl.tensor,
    sums: tl.tensor,
    width: int,
    checks: int,
    syndrome: tl.constexpr,
    has_tails: tl.constexpr,
    block: tl.constexpr,
) -> None:
    # One lane per target edge. Broadcast the same source edge to all
    # lanes and consume neighbors in check order, including exact zeros.
    check = tl.program_id(0)
    base = tl.program_id(1).to(tl.int64) * width
    start = tl.load(offsets + check)
    end = tl.load(offsets + check + 1)
    edge = start + tl.program_id(2) * block + tl.arange(0, block)
    valid = edge < end
    if syndrome:
        bit = tl.load(signs + tl.program_id(1).to(tl.int64) * checks + check)
        value = tl.full((block,), 1.0, tangent.dtype.element_ty)
        value = tl.where(bit, -value, value)
    else:
        value = tl.load(signs + base + edge, mask=valid, other=1.0)
    if has_tails:
        total = tl.full((block,), 0.0, tl.float32)
    for source in range(start, end):
        factor = tl.load(tangent + base + source)
        value = tl.where(edge == source, value, value * factor)
        if has_tails:
            term = tl.load(logs + base + source)
            total = tl.where(edge == source, total, total + term)
    tl.store(output + base + edge, value, mask=valid)
    if has_tails:
        tl.store(sums + base + edge, total, mask=valid)


def check_messages(
    tangent: Tensor,
    signs: Tensor,
    offsets: Tensor,
    degree: int,
    limit: float,
    tails: Tensor | None,
    message_limit: Tensor,
) -> Tensor:
    """Fuse all degree groups. Keep PyTorch's inverse tanh and FP32 tail handling."""
    products = torch.empty_like(tangent)
    if not tangent.numel():
        return products
    logs = None if tails is None else tails.clamp_max_(0.25).mul_(-2).log1p_()
    sums = None if logs is None else torch.empty_like(logs)
    block = min(128, max(32, triton.next_power_of_2(degree)))
    with cuda_device_context(tangent.device):
        for start in range(0, len(tangent), 65535):
            end = min(start + 65535, len(tangent))
            grid = (len(offsets) - 1, end - start, triton.cdiv(degree, block))
            _exclude[grid](
                tangent[start:end],
                signs[start:end],
                None if logs is None else logs[start:end],
                offsets,
                products[start:end],
                None if sums is None else sums[start:end],
                tangent.size(1),
                len(offsets) - 1,
                syndrome=signs.dtype == torch.bool,
                has_tails=logs is not None,
                block=block,
                num_warps=block // 32,
            )
    products.clamp_(-limit, limit)
    if sums is None:
        return products.atanh_().mul_(2)
    # A singleton check has an empty excluded sum and a finite LLR cap.
    odd = sums.expm1_().mul_(-0.5).clamp_min_(torch.finfo(torch.float32).tiny)
    strong = products.sign() * ((1 - odd).log() - odd.log()).minimum(message_limit)
    return torch.where(products.abs() > 0.9, strong, products.atanh().mul_(2))
