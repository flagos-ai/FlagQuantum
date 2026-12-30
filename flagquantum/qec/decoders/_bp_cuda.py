"""Optional CUDA check update for contiguous check-major BP messages."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any, Protocol, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

from flagquantum.compute.local.pytorch import (
    cuda_compile_kernel,
    cuda_device_context,
)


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


# One warp owns a check with up to 128 incident edges. Broadcast each
# tangent once, accumulating up to four products per lane in strict source
# order. Never divide by an individual message (zero tangents are legal).
_WARP = r"""
__device__ __forceinline__ double bound(double v, double cap) {
    return v < -cap ? -cap : (v > cap ? cap : v);
}

extern "C" __global__ void exclude64(
    const double* in, const unsigned char* signs, const long long* offsets,
    double* out, int checks, int edges) {
    constexpr double clip = BP_CLIP;
    constexpr double limit = BP_LIMIT;
    int lane = threadIdx.x & 31;
    int check = blockIdx.x * 4 + threadIdx.x / 32;
    if (check >= checks) return;
    int start = offsets[check], size = int(offsets[check+1]) - start;
    long long base = (long long)blockIdx.y * edges + start;
    double sign = signs[(long long)blockIdx.y*checks + check] ? -1.0 : 1.0;
    double factors[4], values[4];
    #pragma unroll
    for (int j=0; j<4; ++j) {
        int edge = lane + 32*j;
        factors[j] = edge < size
            ? bound(tanh(0.5 * bound(in[base+edge], clip)), limit) : 1.0;
    }
    // Future tiles share the same ordered prefix. Only the current
    // tile skips a factor. Earlier tiles consume the whole suffix.
    double prefix = sign;
    #pragma unroll
    for (int tile=0; tile<4; ++tile) {
        if (32*tile < size) {
            values[tile] = prefix;
            #pragma unroll
            for (int k=0; k<32; ++k) {
                double x = __shfl_sync(0xffffffffu, factors[tile], k);
                #pragma unroll
                for (int j=0; j<tile; ++j) values[j] *= x;
                if (lane != k) values[tile] *= x;
                prefix *= x;
            }
        }
    }
    #pragma unroll
    for (int j=0; j<4; ++j) {
        if (lane+32*j < size)
            out[base+lane+32*j] = 2.0 * atanh(bound(values[j], limit));
    }
}
"""


@lru_cache(maxsize=8)
def _wide_kernel(device: torch.device, clip: float, limit: float) -> Any:
    source = _WARP.replace("BP_CLIP", repr(clip)).replace("BP_LIMIT", repr(limit))
    with cuda_device_context(device):
        return cuda_compile_kernel(source, "exclude64")


def wide_messages(
    outgoing: Tensor, signs: Tensor, offsets: Tensor, clip: float, limit: float
) -> Tensor:
    """Fuse FP64 transforms and ordered check products in one warp per check."""
    checks = offsets.numel() - 1
    products = torch.empty_like(outgoing)
    with cuda_device_context(outgoing.device):
        _wide_kernel(outgoing.device, clip, limit)(
            grid=((checks + 3) // 4, len(outgoing), 1),
            block=(128, 1, 1),
            args=[outgoing, signs, offsets, products, checks, outgoing.size(1)],
        )
    return products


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


@_jit
def _check_parity(
    bits: tl.tensor,
    variables: tl.tensor,
    offsets: tl.tensor,
    result: tl.tensor,
    checks: int,
    pitch: int,
    width: tl.constexpr,
) -> None:
    # Each warp owns one detector. The initial hard decision is broadcast
    # across shots (pitch zero) and later decisions are contiguous.
    task = tl.program_id(0)
    check = task % checks
    row = task // checks
    begin = tl.load(offsets + check)
    end = tl.load(offsets + check + 1)
    edge = begin + tl.arange(0, width)
    col = tl.load(variables + edge, mask=edge < end, other=0)
    value = tl.load(bits + row.to(tl.int64) * pitch + col, mask=edge < end, other=0)
    tl.store(result + task, tl.sum(value.to(tl.int32), 0) & 1)


def check_parity(
    bits: Tensor, variables: Tensor, offsets: Tensor, degree: int
) -> Tensor:
    checks = offsets.numel() - 1
    out = bits.new_empty((len(bits), checks))
    with cuda_device_context(bits.device):
        _check_parity[(out.numel(),)](
            bits,
            variables,
            offsets,
            out,
            checks,
            bits.stride(0),
            width=triton.next_power_of_2(degree),
            num_warps=1,
        )
    return out


@_jit
def _update_columns(
    prior: tl.tensor,
    starts: tl.tensor,
    order: tl.tensor,
    incoming: tl.tensor,
    total: tl.tensor,
    outgoing: tl.tensor,
    columns: int,
    edges: int,
    depth: tl.constexpr,
    block: tl.constexpr,
) -> None:
    col = tl.program_id(0) * block + tl.arange(0, block)
    row = tl.program_id(1).to(tl.int64)
    valid = col < columns
    begin = tl.load(starts + col, mask=valid, other=0)
    end = tl.load(starts + col + 1, mask=valid, other=0)
    value = tl.load(prior + col, mask=valid, other=0.0)
    # Keep the exact order of additions used by the layered tensor update.
    # Deferring stores avoids a second gather from global memory.
    indices = ()
    messages = ()
    for k in tl.static_range(depth):
        use = begin + k < end
        edge = tl.load(order + begin + k, mask=use, other=0)
        msg = tl.load(incoming + row * edges + edge, mask=use, other=0.0)
        value = tl.where(use, value + msg, value)
        indices += (edge,)  # type: ignore[assignment]
        messages += (msg,)  # type: ignore[assignment]
    tl.store(total + row * columns + col, value, mask=valid)
    for k in tl.static_range(depth):
        tl.store(
            outgoing + row * edges + indices[k],
            value - messages[k],
            mask=begin + k < end,
        )


def update_columns(
    prior: Tensor,
    starts: Tensor,
    order: Tensor,
    incoming: Tensor,
    outgoing: Tensor,
    depth: int,
) -> Tensor:
    result = prior.new_empty((len(incoming), prior.numel()))
    with cuda_device_context(prior.device):
        _update_columns[(triton.cdiv(prior.numel(), 128), len(incoming))](
            prior,
            starts,
            order,
            incoming,
            result,
            outgoing,
            prior.numel(),
            order.numel(),
            depth=depth,
            block=128,
            num_warps=4,
        )
    return result
