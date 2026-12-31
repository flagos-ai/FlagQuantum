"""Check thin SVD factors and summarize one spectrum per MPS bond."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _factor_tiles(
    u: tl.tensor,
    vh: tl.tensor,
    flags: tl.tensor,
    u_count: tl.constexpr,
    v_count: tl.constexpr,
    tiles: tl.constexpr,
    block: tl.constexpr,
) -> None:
    bond = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    i = tile * block + tl.arange(0, block)
    a = tl.load(u + bond * u_count + i, i < u_count, 0.0)
    b = tl.load(vh + bond * v_count + i, i < v_count, 0.0)
    valid = tl.min(
        ((tl.abs(a) < float("inf")) & (tl.abs(b) < float("inf"))).to(tl.int32), axis=0
    )
    tl.store(flags + bond * tiles + tile, valid)


@jit
def _svd_stats_kernel(
    u: tl.tensor,
    s: tl.tensor,
    vh: tl.tensor,
    out: tl.tensor,
    u_count: tl.constexpr,
    v_count: tl.constexpr,
    width: tl.constexpr,
    limit: tl.constexpr,
    cutoff: tl.tensor,
    block: tl.constexpr,
    spectrum_block: tl.constexpr,
    tiles: tl.constexpr,
) -> None:
    bond = tl.program_id(0)
    i = tl.arange(0, block)
    if tiles > 0:
        flags = tl.load(u + bond * tiles + i, i < tiles, 1)
        valid = tl.min(flags.to(tl.int32), axis=0)
    else:
        a = tl.load(u + bond * u_count + i, i < u_count, 0.0)
        b = tl.load(vh + bond * v_count + i, i < v_count, 0.0)
        valid = tl.min(
            ((tl.abs(a) < float("inf")) & (tl.abs(b) < float("inf"))).to(tl.int32),
            axis=0,
        )
    j = tl.arange(0, spectrum_block)
    x = tl.load(s + bond * width + j, j < width, 0.0)
    valid = valid & tl.min((tl.abs(x) < float("inf")).to(tl.int32), axis=0)
    count = tl.sum((x > cutoff).to(tl.int32), axis=0)
    rank = tl.minimum(limit, tl.where(cutoff > 0.0, tl.maximum(1, count), width))
    last = tl.sum(tl.where(j == rank - 1, x, 0.0), axis=0)
    first = tl.sum(tl.where(j == rank, x, 0.0), axis=0)
    tail = tl.where(j >= rank, x, 0.0)
    tl.store(out + 3 * bond, tl.where(valid != 0, rank, 0))
    tl.store(out + 3 * bond + 1, tl.abs(last - first))
    tl.store(out + 3 * bond + 2, tl.sum(tail * tail, axis=0))


def svd_bond_statistics(
    u: torch.Tensor, s: torch.Tensor, vh: torch.Tensor, limit: int, cutoff: float
) -> list[list[float]]:
    """Return rank (zero signals a failed factor check), gap and squared tail."""
    if (
        s.ndim not in (2, 3)
        or not s.numel()
        or u.ndim != s.ndim + 1
        or vh.ndim != s.ndim + 1
    ):
        raise ValueError("Expected nonempty batched SVD factors")
    width = s.shape[-1]
    count = s.numel() // width
    rows, cols = u.shape[-2], vh.shape[-1]
    if (
        not s.is_cuda
        or s.dtype != torch.float32
        or not 0 < count <= 65535
        or not 1 <= limit <= width
        or not width == min(rows, cols)
        or max(rows, cols) > 2048
        or u.shape != (*s.shape[:-1], rows, width)
        or vh.shape != (*s.shape[:-1], width, cols)
        or any(x.device != s.device or x.dtype != torch.complex64 for x in (u, vh))
    ):
        raise ValueError("Invalid CUDA MPS SVD factors")

    # Only finiteness matters for the vectors. Read the contiguous storage
    # order of column-major solver outputs without transposing their data.
    def parts(t: torch.Tensor) -> torch.Tensor:
        view = t if t.is_contiguous() else t.transpose(-2, -1)
        if view.is_conj():
            view = view.conj()
        return torch.view_as_real(view.resolve_neg().contiguous())

    out = s.new_empty(count, 3)
    u_count = 2 * rows * width
    v_count = 2 * cols * width
    with torch.accelerator.device_index(s.device.index):
        left, right = parts(u), parts(vh)
        size = max(u_count, v_count)
        tiles = 0
        # Keep the original single launch for small factors. For large
        # factors, reduce bounded tiles first and keep all flags on device.
        if size > 8192:
            tiles = (size + 2047) // 2048
            flags = torch.empty((count, tiles), dtype=torch.uint8, device=s.device)
            _factor_tiles[(count, tiles)](
                left, right, flags, u_count, v_count, tiles, 2048
            )
            left = flags
        _svd_stats_kernel[(count,)](
            left,
            s.contiguous(),
            right,
            out,
            u_count,
            v_count,
            width,
            limit,
            float(cutoff),
            1 << ((tiles or size) - 1).bit_length(),
            1 << (width - 1).bit_length(),
            tiles,
        )
    return out.tolist()


__all__ = ["svd_bond_statistics"]
