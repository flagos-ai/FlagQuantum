"""Fused directed proposals and length-eight path resolution on CUDA."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import triton
import triton.language as tl

from flagquantum.qec._surgery.device_sampling import _DeviceSampler


@triton.jit
def _search(cdf, low, high, u, depth: tl.constexpr):
    # Each reachable interval ends with 1, and uniforms are strictly below 1.
    for _ in tl.static_range(depth):
        mid = (low + high) // 2
        advance = tl.load(cdf + mid) <= u
        low = tl.where(advance, mid + 1, low)
        high = tl.where(advance, high, mid)
    return low


@triton.jit
def _swap(keys, a, b):
    reverse = tl.load(keys + a) > tl.load(keys + b)
    return tl.where(reverse, b, a), tl.where(reverse, a, b)


@triton.jit
def _sort_four(keys, a, b, c, d):
    a, b = _swap(keys, a, b)
    c, d = _swap(keys, c, d)
    a, c = _swap(keys, a, c)
    b, d = _swap(keys, b, d)
    b, c = _swap(keys, b, c)
    return a, b, c, d


@triton.jit
def _chain(relation, width, a, b, c, d):
    return (
        tl.load(relation + a * width + b)
        & tl.load(relation + b * width + c)
        & tl.load(relation + c * width + d)
    )


@triton.jit
def _propose(
    blocks,
    uniforms,
    cdf,
    indices,
    projection,
    first,
    stops,
    steps,
    after,
    support_keys,
    pairs,
    rank,
    table,
    out,
    counts,
    n,
    width,
    edges,
    threshold,
    order: tl.constexpr,
    depth: tl.constexpr,
    support: tl.constexpr,
    split: tl.constexpr,
    tile: tl.constexpr,
):
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    # Tail lanes duplicate a valid row for indirect reads and never write.
    row = tl.where(offset < n, offset, 0).to(tl.int64)
    if order == 4:
        block = tl.load(blocks + row)
        start = block * width
    else:
        start = row * 0
    projected = ()
    mechanisms = ()
    for k in tl.static_range(order):
        u = tl.load(uniforms + row * order + k)
        index = _search(cdf, start, start + width - 1, u, depth)
        mechanism = tl.load(indices + index)
        mechanisms += (mechanism,)
        projected += (tl.load(projection + mechanism),)
    a, b, c, d = projected[0], projected[1], projected[2], projected[3]
    keep = (a != b) & (a != c) & (a != d) & (b != c) & (b != d) & (c != d)
    if order == 4:
        stop = tl.load(stops + block)
        keep &= (
            (tl.load(first + a) < stop)
            | (tl.load(first + b) < stop)
            | (tl.load(first + c) < stop)
            | (tl.load(first + d) < stop)
        )
        if support:
            p, q, r, s = _sort_four(support_keys, a, b, c, d)
            keep &= (tl.load(first + p) == tl.load(first + q)) | _chain(
                pairs, edges, p, q, r, s
            )
        p, q, r, s = _sort_four(steps, a, b, c, d)
        keep &= ~_chain(after, edges, p, q, r, s)
    if split:
        x, y, z, w = _sort_four(rank, a, b, c, d)
        if order == 5:
            e = projected[4]
            keep &= (a != e) & (b != e) & (c != e) & (d != e)
            w, v = _swap(rank, w, e)
            z, w = _swap(rank, z, w)
            y, z = _swap(rank, y, z)
            x, y = _swap(rank, x, y)
            path = (x, y, z, w, v)
        else:
            path = (x, y, z, w)
        state = row * 0
        for j in tl.static_range(order):
            # The automaton's -1 sentinel is absorbing. Never dereference it.
            nxt = tl.load(table + state * edges + path[j], state >= 0, other=-1)
            state = nxt
        keep &= state < threshold
    # Preserve proposal order within each tile. Tail lanes must never
    # contribute to the scan, even if their duplicated candidate passes.
    valid = keep & (offset < n)
    flags = valid.to(tl.int32)
    local = tl.cumsum(flags, axis=0) - 1
    base = tl.program_id(0).to(tl.int64) * tile
    for k in tl.static_range(order):
        tl.store(out + (base + local) * order + k, mechanisms[k], valid)
    tl.store(counts + tl.program_id(0), tl.sum(flags, axis=0))


@triton.jit
def _compact(source, ends, out, order: tl.constexpr, tile: tl.constexpr):
    # Exclusive tile offsets give deterministic destinations regardless
    # of the execution order of the programs.
    pid = tl.program_id(0)
    first = tl.load(ends + pid - 1, pid > 0, other=0)
    last = tl.load(ends + pid)
    lane = tl.arange(0, tile)
    valid = lane < last - first
    src = (pid.to(tl.int64) * tile + lane) * order
    dst = (first + lane) * order
    for k in tl.static_range(order):
        value = tl.load(source + src + k, valid, other=0)
        tl.store(out + dst + k, value, valid)


@triton.jit
def _paths(
    cdfs,
    draws,
    table,
    offsets,
    mechanism_cdf,
    valid,
    uniforms,
    out,
    n,
    width,
    edge_depth: tl.constexpr,
    mech_depth: tl.constexpr,
    tile: tl.constexpr,
):
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    row = tl.where(offset < n, offset, 0).to(tl.int64)
    state = row * 0
    for k in tl.static_range(4):
        start = state * width
        index = _search(
            cdfs[k], start, start + width - 1, tl.load(draws[k] + row), edge_depth
        )
        state = tl.load(table + index)
        edge = index - start
        low = tl.load(offsets + edge)
        high = tl.load(offsets + edge + 1) - 1
        pos = _search(
            mechanism_cdf, low, high, tl.load(uniforms + 4 * row + k), mech_depth
        )
        tl.store(out + 4 * row + k, tl.load(valid + pos), offset < n)


class _TritonSampler(_DeviceSampler):
    """Keep the original random stream and compact accepted rows in order."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.support_keys = None
        if self.pairs is not None:
            width = len(self.first)
            self.support_keys = self.first * width + torch.arange(
                width, device=self.device
            )

    def _candidates(self, n: int, order: int) -> torch.Tensor:
        four = order == 4
        if four:
            blocks = torch.searchsorted(self.blocks, self._uniform(n), right=True)
            probs, indices = self.probs, self.indices
        else:
            blocks = None
            probs, indices = self.visible_cdf, self.visible
        width = probs.shape[-1]
        ids = torch.empty((n, order), device=self.device, dtype=torch.long)
        tiles = triton.cdiv(n, 128)
        counts = torch.empty(tiles, device=self.device, dtype=torch.int32)
        _propose[(tiles,)](
            blocks,
            self._uniform(n, order),
            probs,
            indices,
            self.ids,
            self.first,
            self.stops,
            self.steps,
            self.after,
            self.support_keys,
            self.pairs,
            getattr(self, "rank", None),
            getattr(self, "table", None),
            ids,
            counts,
            n,
            width,
            len(self.first),
            self.threshold if four and self.split else 0,
            order,
            (width - 1).bit_length(),
            four and self.pairs is not None,
            self.split,
            128,
        )
        ends = counts.cumsum(0, dtype=torch.int64)
        # Read one count for the next rejection round. Allocate only the
        # accepted rows so repeated draws do not retain entire proposals.
        size = int(ends[-1].item())
        if tiles == 1:
            return ids[:size]
        result = ids.new_empty((size, order))
        if size:
            _compact[(tiles,)](ids, ends, result, order, 128)
        return result

    @staticmethod
    def _groups(kind: torch.Tensor) -> Iterator[torch.Tensor]:
        # One boundary transfer replaces three dynamic nonzero calls.
        ordered, rows = kind.sort(stable=True)
        cuts = torch.searchsorted(ordered, torch.arange(1, 3, device=kind.device))
        a, b = cuts.tolist()
        yield rows[:a]
        yield rows[a:b]
        yield rows[b:]

    def _eight(self, n: int) -> torch.Tensor:
        ids = torch.empty((n, 4), device=self.device, dtype=torch.long)
        width = self.table.shape[1]
        # Preserve the four original RNG launches and the final matrix draw.
        _paths[(triton.cdiv(n, 128),)](
            tuple(self.next_edge),
            tuple(self._uniform(n) for _ in range(4)),
            self.table,
            self.offsets,
            self.mechanisms,
            self.valid,
            self._uniform(n, 4),
            ids,
            n,
            width,
            (width - 1).bit_length(),
            self.depth,
            128,
        )
        return ids
