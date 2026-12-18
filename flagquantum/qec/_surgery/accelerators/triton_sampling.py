"""Fused directed proposals and length-eight path resolution on CUDA."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import triton
import triton.language as tl

from flagquantum.qec._surgery.accelerators.device_sampling import (
    _DeviceSampler,
    _proposal_size,
)


@triton.jit  # type: ignore[untyped-decorator]
def _search(
    cdf: tl.tensor, low: tl.tensor, high: tl.tensor, u: tl.tensor, depth: tl.constexpr
) -> tl.tensor:
    # Each reachable interval ends with 1, and uniforms are strictly below 1.
    for _ in tl.static_range(depth):
        mid = (low + high) // 2
        advance = tl.load(cdf + mid) <= u
        low = tl.where(advance, mid + 1, low)
        high = tl.where(advance, high, mid)
    return low


@triton.jit  # type: ignore[untyped-decorator]
def _swap(keys: tl.tensor, a: tl.tensor, b: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    reverse = tl.load(keys + a) > tl.load(keys + b)
    return tl.where(reverse, b, a), tl.where(reverse, a, b)


@triton.jit  # type: ignore[untyped-decorator]
def _sort_four(
    keys: tl.tensor, a: tl.tensor, b: tl.tensor, c: tl.tensor, d: tl.tensor
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    a, b = _swap(keys, a, b)
    c, d = _swap(keys, c, d)
    a, c = _swap(keys, a, c)
    b, d = _swap(keys, b, d)
    b, c = _swap(keys, b, c)
    return a, b, c, d


@triton.jit  # type: ignore[untyped-decorator]
def _chain(
    relation: tl.tensor,
    width: tl.tensor,
    a: tl.tensor,
    b: tl.tensor,
    c: tl.tensor,
    d: tl.tensor,
) -> tl.tensor:
    return (
        tl.load(relation + a * width + b)
        & tl.load(relation + b * width + c)
        & tl.load(relation + c * width + d)
    )


@triton.jit  # type: ignore[untyped-decorator]
def _propose(
    blocks: tl.tensor,
    uniforms: tl.tensor,
    cdf: tl.tensor,
    indices: tl.tensor,
    projection: tl.tensor,
    first: tl.tensor,
    stops: tl.tensor,
    steps: tl.tensor,
    after: tl.tensor,
    support_keys: tl.tensor,
    pairs: tl.tensor,
    rank: tl.tensor,
    table: tl.tensor,
    out: tl.tensor,
    counts: tl.tensor,
    n: tl.tensor,
    width: tl.tensor,
    edges: tl.tensor,
    threshold: tl.tensor,
    order: tl.constexpr,
    depth: tl.constexpr,
    support: tl.constexpr,
    split: tl.constexpr,
    tile: tl.constexpr,
) -> None:
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    # Tail lanes duplicate a valid row for indirect reads and never write.
    row = tl.where(offset < n, offset, 0).to(tl.int64)
    if order == 4:
        block = tl.load(blocks + row)
        start = block * width
    else:
        start = row * 0
    projected = ()  # type: tuple[tl.tensor, ...]
    mechanisms = ()  # type: tuple[tl.tensor, ...]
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
            path = (x, y, z, w, v)  # type: tuple[tl.tensor, ...]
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


@triton.jit  # type: ignore[untyped-decorator]
def _compact(
    source: tl.tensor,
    ends: tl.tensor,
    out: tl.tensor,
    order: tl.constexpr,
    tile: tl.constexpr,
) -> None:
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


@triton.jit  # type: ignore[untyped-decorator]
def _anchors(
    choices: tl.tensor,
    uniforms: tl.tensor,
    lead: tl.tensor,
    second: tl.tensor,
    successors: tl.tensor,
    starts: tl.tensor,
    other: tl.tensor,
    stop: tl.tensor,
    links: tl.tensor,
    ordered: tl.tensor,
    steps: tl.tensor,
    after: tl.tensor,
    rank: tl.tensor,
    table: tl.tensor,
    out: tl.tensor,
    counts: tl.tensor,
    n: tl.tensor,
    width: tl.tensor,
    threshold: tl.tensor,
    paired: tl.constexpr,
    depth: tl.constexpr,
    tile: tl.constexpr,
) -> None:
    """Filter projected proposals before resolving parallel mechanisms."""
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    row = tl.where(offset < n, offset, 0).to(tl.int64)
    k = tl.load(choices + row)
    repeat = k >= width
    a = tl.load(lead + k)
    base = tl.load(second + k)
    low = (base + tl.where(repeat, width, 0)) * width
    draws = ()  # type: tuple[tl.tensor, ...]
    for j in tl.static_range(3):
        u = tl.load(uniforms + 3 * row + j)
        draws += (_search(successors, low, low + width - 1, u, depth) - low,)
    b = tl.where(repeat, base, draws[0])
    c, d = draws[1], draws[2]
    b, c = tl.minimum(b, c), tl.maximum(b, c)
    c, d = tl.minimum(c, d), tl.maximum(c, d)
    b, c = tl.minimum(b, c), tl.maximum(b, c)
    keep = (a < b) & (b < c) & (c < d)
    star = (
        tl.load(links + a * width + b)
        & tl.load(links + a * width + c)
        & tl.load(links + a * width + d)
    )
    cut = tl.load(stop + a)
    endpoint = tl.minimum(tl.load(other + a), tl.load(other + b))
    first_c = tl.load(starts + c)
    silent = (first_c == tl.load(starts + d)) | (
        tl.minimum(endpoint, cut) == tl.minimum(first_c, cut)
    )
    keep &= (~repeat) | ((~star) & silent)
    if paired:
        keep &= ((tl.load(starts + a) == tl.load(starts + b)) & silent) | (
            tl.load(links + b * width + c) & tl.load(links + b * width + d)
        )
    x, y = tl.load(ordered + a), tl.load(ordered + b)
    z, w = tl.load(ordered + c), tl.load(ordered + d)
    p, q, r, s = _sort_four(steps, x, y, z, w)
    keep &= ~_chain(after, width, p, q, r, s)
    path = _sort_four(rank, x, y, z, w)
    state = row * 0
    for j in tl.static_range(4):
        state = tl.load(table + state * width + path[j], state >= 0, other=-1)
    valid = (offset < n) & keep & (state < threshold)
    local = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    dest = (tl.program_id(0).to(tl.int64) * tile + local) * 4
    edges = (x, y, z, w)
    for j in tl.static_range(4):
        tl.store(out + dest + j, edges[j], valid)
    tl.store(counts + tl.program_id(0), tl.sum(valid.to(tl.int32), axis=0))


@triton.jit  # type: ignore[untyped-decorator]
def _paths(
    cdfs: tl.tensor,
    edge_offsets: tl.tensor,
    edge_ids: tl.tensor,
    draws: tl.tensor,
    table: tl.tensor,
    offsets: tl.tensor,
    mechanism_cdf: tl.tensor,
    valid: tl.tensor,
    uniforms: tl.tensor,
    out: tl.tensor,
    n: tl.tensor,
    width: tl.tensor,
    edge_depth: tl.constexpr,
    mech_depth: tl.constexpr,
    tile: tl.constexpr,
) -> None:
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    row = tl.where(offset < n, offset, 0).to(tl.int64)
    state = row * 0
    for k in tl.static_range(4):
        low = tl.load(edge_offsets[k] + state)
        high = tl.load(edge_offsets[k] + state + 1) - 1
        index = _search(cdfs[k], low, high, tl.load(draws[k] + row), edge_depth)
        edge = tl.load(edge_ids[k] + index).to(tl.int64)
        state = tl.load(table + state * width + edge)
        low = tl.load(offsets + edge)
        high = tl.load(offsets + edge + 1) - 1
        pos = _search(
            mechanism_cdf, low, high, tl.load(uniforms + 4 * row + k), mech_depth
        )
        tl.store(out + 4 * row + k, tl.load(valid + pos), offset < n)


@triton.jit  # type: ignore[untyped-decorator]
def _xor_effects(
    ids: tl.tensor,
    effects: tl.tensor,
    output: tl.tensor,
    size: tl.tensor,
    width: tl.tensor,
    order: tl.constexpr,
    tile: tl.constexpr,
) -> None:
    """Gather and XOR one packed byte per lane without intermediate rows."""
    pos = tl.program_id(0).to(tl.int64) * tile + tl.arange(0, tile)
    valid = pos < size
    row = pos // width
    column = pos % width
    value = tl.full((tile,), 0, tl.uint8)
    for k in tl.static_range(order):
        mechanism = tl.load(ids + row * order + k, valid, 0)
        value = value ^ tl.load(effects + mechanism * width + column, valid, 0)
    tl.store(output + pos, value, valid)


class _TritonSampler(_DeviceSampler):
    """Keep the original random stream and compact accepted rows in order."""

    def _pack_effects(self, ids: torch.Tensor) -> torch.Tensor:
        effects = self.tables.effects
        width = effects.shape[1]
        packed = effects.new_empty((len(ids), width))
        _xor_effects[(triton.cdiv(packed.numel(), 256),)](
            ids.contiguous(), effects, packed, packed.numel(), width, ids.shape[1], 256
        )
        return packed

    def _rejection_step(
        self, n: int, remaining: int, order: int, acceptance: float
    ) -> torch.Tensor:
        size = _proposal_size(n, remaining, acceptance)
        # At low acceptance several consecutive rounds normally hit the
        # same 4*n cap. Predict only the initial run and bound temporary
        # storage to four rounds. Small draws often change size early.
        if size < 4 * n or n < 512 or acceptance > 0.125:
            return self._candidates(size, order)
        rounds = min(4, int(remaining / (size * acceptance)))
        if rounds < 2:
            return self._candidates(size, order)
        state = self.generator.get_state()
        accepted, prior = self._proposals(size, order, rounds)
        # The remaining count decreases monotonically. Checking the size
        # before the last round also certifies every preceding draw shape.
        if (
            prior >= remaining
            or _proposal_size(n, remaining - prior, acceptance) != size
        ):
            self.generator.set_state(state)
            return self._candidates(size, order)
        return accepted

    def _candidates(self, n: int, order: int) -> torch.Tensor:
        return self._proposals(n, order, 1)[0]

    def _proposals(self, n: int, order: int, rounds: int) -> tuple[torch.Tensor, int]:
        """Compact tiles in draw order and read the last two totals together."""
        tiles = triton.cdiv(n, 128)
        total = rounds * tiles
        ids = torch.empty((total * 128, order), device=self.device, dtype=torch.long)
        counts = torch.empty(total, device=self.device, dtype=torch.int32)
        # Keep the original RNG calls. Pad each round to a tile boundary
        # so the joint prefix sum preserves draw order even for partial tiles.
        for i in range(rounds):
            first = i * tiles
            stop = first + tiles
            self._propose_round(
                n, order, ids[first * 128 : stop * 128], counts[first:stop]
            )
        ends = counts.cumsum(0, dtype=torch.int64)
        if rounds == 1:
            size, prior = int(ends[-1].item()), 0
        else:
            prior, size = ends[-tiles - 1 :: tiles].tolist()
        if total == 1:
            return ids[:size], prior
        result = ids.new_empty((size, order))
        if size:
            _compact[(total,)](ids, ends, result, order, 128)
        return result, prior

    def _propose_round(
        self, n: int, order: int, ids: torch.Tensor, counts: torch.Tensor
    ) -> None:
        four = order == 4
        if four:
            blocks = torch.searchsorted(
                self.tables.blocks, self._uniform(n), right=True
            )
            probs, indices = self.tables.probs, self.tables.indices
        else:
            blocks = None
            probs, indices = self.tables.visible_cdf, self.tables.visible
        width = probs.shape[-1]
        _propose[(len(counts),)](
            blocks,
            self._uniform(n, order),
            probs,
            indices,
            self.tables.ids,
            self.tables.first,
            self.tables.stops,
            self.tables.steps,
            self.tables.after,
            self.tables.support_keys,
            self.tables.pairs,
            getattr(self.tables, "rank", None),
            getattr(self.tables, "table", None),
            ids,
            counts,
            n,
            width,
            len(self.tables.first),
            self.tables.threshold if four and self.tables.split else 0,
            order,
            (width - 1).bit_length(),
            four and self.tables.pairs is not None,
            self.tables.split,
            128,
        )

    @staticmethod
    def _groups(kind: torch.Tensor) -> Iterator[torch.Tensor]:
        # One boundary transfer replaces three dynamic nonzero calls.
        ordered, rows = kind.sort(stable=True)
        cuts = torch.searchsorted(ordered, torch.arange(1, 3, device=kind.device))
        a, b = cuts.tolist()
        yield rows[:a]
        yield rows[a:b]
        yield rows[b:]

    def _anchor_edges(self, n: int) -> torch.Tensor:
        t = self.tables
        assert t.anchor is not None
        width = len(t.starts)
        choices = torch.searchsorted(t.anchor, self._uniform(n), right=True)
        tiles = triton.cdiv(n, 128)
        edges = choices.new_empty((tiles * 128, 4))
        counts = choices.new_empty(tiles, dtype=torch.int32)
        _anchors[(tiles,)](
            choices,
            self._uniform(n, 3),
            t.lead,
            t.second,
            t.successors,
            t.starts,
            t.other,
            t.stop,
            t.links,
            t.ordered,
            t.steps,
            t.after,
            t.rank,
            t.table,
            edges,
            counts,
            n,
            width,
            t.threshold,
            t.paired,
            (width - 1).bit_length(),
            128,
        )
        ends = counts.cumsum(0, dtype=torch.int64)
        size = int(ends[-1].item())
        if tiles == 1 or size == 0:
            return edges[:size]
        result = edges.new_empty((size, 4))
        _compact[(tiles,)](edges, ends, result, 4, 128)
        return result

    def _eight(self, n: int) -> torch.Tensor:
        if self.tables.residual is not None:
            return super()._eight(n)
        ids = torch.empty((n, 4), device=self.device, dtype=torch.long)
        width = self.tables.table.shape[1]
        # Preserve the four original RNG launches and the final matrix draw.
        _paths[(triton.cdiv(n, 128),)](
            self.tables.next_edge,
            self.tables.edge_offsets,
            self.tables.edge_ids,
            tuple(self._uniform(n) for _ in range(4)),
            self.tables.table,
            self.tables.offsets,
            self.tables.mechanisms,
            self.tables.valid,
            self._uniform(n, 4),
            ids,
            n,
            width,
            (width - 1).bit_length(),
            self.tables.depth,
            128,
        )
        return ids
