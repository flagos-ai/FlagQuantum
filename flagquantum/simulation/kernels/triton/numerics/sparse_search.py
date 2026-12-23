"""Persistent sparse path generation for connected binary bond networks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _count_bits(bits: tl.tensor) -> tl.tensor:
    # Each word stores 16 bits. Keep the upper half clear for signed reductions.
    x = bits - ((bits >> 1) & 0x5555)
    x = (x & 0x3333) + ((x >> 2) & 0x3333)
    x = (x + (x >> 4)) & 0x0F0F
    return tl.sum((x + (x >> 8)) & 0x1F, axis=1)


@jit
def _renumber(x: tl.tensor, i: tl.tensor, j: tl.tensor, last: tl.tensor) -> tl.tensor:
    return tl.where(
        (x == i) | (x == j), last, x - (x > i).to(tl.int32) - (x > j).to(tl.int32)
    )


@jit
def _search(
    masks: tl.tensor,
    edges: tl.tensor,
    draws: tl.tensor,
    pairs: tl.tensor,
    metrics: tl.tensor,
    steps: tl.tensor,
    edge_count: tl.tensor,
    words: tl.constexpr,
    block: tl.constexpr,
    treewidth_first: tl.constexpr,
) -> None:
    trial = tl.program_id(0)
    lanes = tl.arange(0, block)
    offsets = tl.arange(0, words)
    left = tl.load(edges + 2 * lanes, lanes < edge_count, other=0).to(tl.int32)
    right = tl.load(edges + 2 * lanes + 1, lanes < edge_count, other=0).to(tl.int32)
    a = tl.load(masks + left[:, None] * words + offsets[None, :])
    b = tl.load(masks + right[:, None] * words + offsets[None, :])
    # Nine index bits cover 512 nodes. With up to 512 labels the maximum key is
    # (512 * 513 + 512) * 262144 + 511 * 512 + 511, well inside int64.
    sentinel = tl.full((), 4611686018427387904, tl.int64)
    label_count: tl.constexpr = words * 16
    for step in range(steps):
        # A contracted bond appears at exactly two endpoints. XOR cancels
        # internal bonds while preserving every outgoing edge and open leg.
        merged = a ^ b
        size = _count_bits(merged)
        shared = _count_bits(a & b)
        cost = size + shared
        lo = tl.minimum(left, right)
        hi = tl.maximum(left, right)
        quality = (label_count - shared) * 513 + size
        if treewidth_first:
            quality = tl.where(trial == 0, size * 513 + cost, quality)
        # For binary bonds, size and shared determine cost and vice versa.
        key = (
            quality.to(tl.int64) * 262144
            + lo.to(tl.int64) * 512
            + hi.to(tl.int64)
        )
        key = tl.where(lo != hi, key, sentinel)
        # Parallel edges have identical keys. Skip all copies of each minimum
        # together so that the random pool samples distinct pairs.
        first = tl.min(key, axis=0)
        second = tl.min(tl.where(key > first, key, sentinel), axis=0)
        third = tl.min(tl.where(key > second, key, sentinel), axis=0)
        fourth = tl.min(tl.where(key > third, key, sentinel), axis=0)
        pool = tl.where(
            fourth < sentinel,
            4,
            tl.where(third < sentinel, 3, tl.where(second < sentinel, 2, 1)),
        )
        draw = tl.load(draws + trial * steps + step)
        rank = (draw * draw * pool).to(tl.int32)
        selected = tl.where(
            rank == 0,
            first,
            tl.where(rank == 1, second, tl.where(rank == 2, third, fourth)),
        )
        i = ((selected >> 9) & 511).to(tl.int32)
        j = (selected & 511).to(tl.int32)
        matches = key == selected
        pos = trial * steps + step
        tl.store(pairs + 2 * pos, i)
        tl.store(pairs + 2 * pos + 1, j)
        tl.store(
            metrics + 2 * trial * steps + step,
            tl.max(tl.where(matches, size, 0), axis=0),
        )
        tl.store(
            metrics + (2 * trial + 1) * steps + step,
            tl.max(tl.where(matches, cost, 0), axis=0),
        )
        chosen = tl.max(tl.where(matches[:, None], merged, 0), axis=0)
        a = tl.where(((left == i) | (left == j))[:, None], chosen[None, :], a)
        b = tl.where(((right == i) | (right == j))[:, None], chosen[None, :], b)
        left = _renumber(left, i, j, steps - step - 1)
        right = _renumber(right, i, j, steps - step - 1)


def generate_bonds(
    masks: torch.Tensor,
    edges: torch.Tensor,
    draws: torch.Tensor,
    *,
    treewidth_first: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch on prevalidated packed bond incidences and return log2 metrics."""
    batch, steps = draws.shape
    words = masks.size(1)
    count = edges.size(0)
    if not (
        draws.is_cuda
        and masks.device == edges.device == draws.device
        and masks.shape == (steps + 1, words)
        and 1 <= steps <= 511
        and 1 <= count <= 512
        and words in (1, 2, 4, 8, 16, 32)
        and edges.shape == (count, 2)
        and draws.dtype == torch.float64
        and masks.dtype == torch.int32
        and edges.dtype == torch.int64
        and all(x.is_contiguous() for x in (masks, edges, draws))
    ):
        raise ValueError("invalid packed CUDA bond search inputs")
    pairs = draws.new_empty((batch, steps, 2), dtype=torch.int64)
    metrics = draws.new_empty((batch, 2, steps), dtype=torch.int64)
    with torch.accelerator.device_index(draws.device.index):
        _search[(batch,)](
            masks,
            edges,
            draws,
            pairs,
            metrics,
            steps,
            count,
            words=words,
            block=1 << (count - 1).bit_length(),
            treewidth_first=treewidth_first,
        )
    return pairs, metrics
