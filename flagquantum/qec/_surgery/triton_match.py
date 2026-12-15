"""Optional Triton kernel for bounded minimum-weight matching on packed rows."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import triton
import triton.language as tl


def _pairings(nodes: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    """List each perfect matching once by pairing the first remaining node."""
    if not nodes:
        yield ()
        return
    for i in range(1, len(nodes)):
        for tail in _pairings(nodes[1:i] + nodes[i + 1 :]):
            yield (nodes[0], nodes[i], *tail)


def _patterns(device: torch.device) -> torch.Tensor:
    # 105 matchings of eight slots. Repeat legal entries to fill a power of two.
    rows = list(_pairings(tuple(range(8))))
    rows.extend(rows[: 128 - len(rows)])
    return torch.tensor(rows, dtype=torch.int32, device=device).T.contiguous()


@triton.jit
def _match_rows(
    data: tl.tensor,
    pairs: tl.tensor,
    plan: tl.tensor,
    patterns: tl.tensor,
    output: tl.tensor,
    block: tl.constexpr,
) -> None:
    shot = tl.program_id(0)
    stride = tl.load(plan)
    labels = tl.load(plan + 1)
    cuts = tl.load(plan + 2)
    idx = tl.arange(0, block)
    options = tl.arange(0, 128)
    inf = 1073741823
    prediction = tl.full((), 0, tl.int32)
    carry = tl.full((), 0, tl.uint64)
    failed = tl.full((), 0, tl.int1)
    for w in range(cuts):
        cut = plan + 3 + 4 * w
        left = tl.load(cut)
        stop = tl.load(cut + 1)
        width = tl.load(cut + 2) - left
        offset = tl.load(cut + 3)
        table = pairs + offset * 4
        byte = tl.load(data + shot * stride + (left + idx) // 8, idx < width, 0).to(
            tl.int32
        )
        fired = ((byte >> (idx % 8)) & 1) != 0
        flips = ((carry >> (idx % 64).to(tl.uint64)) & 1) != 0
        active = fired ^ ((idx < 64) & flips)
        components = tl.load(table + idx * (width + 2) * 4 + 3, idx < width, 0)
        count = tl.sum(active.to(tl.int32), 0)
        failed = failed | (count > 32)
        low = tl.full((), 0, tl.int32)
        high = tl.full((), 0, tl.int32)
        while (count > 0) & (~failed):
            root = tl.min(tl.where(active, components, width), 0)
            group = active & (components == root)
            n = tl.sum(group.to(tl.int32), 0)
            failed = failed | (n > 8)
            # Odd components get one boundary endpoint. Remaining padding
            # slots must pair only with one another at zero cost.
            selected = group | ((idx == width) & ((n % 2) == 1))
            # Compact only the eight active slots instead of sorting the
            # full window. All candidate lanes gather from this same vector.
            rank = tl.cumsum(selected.to(tl.int32), 0)
            nodes = tl.full((128,), 0, tl.int32)
            for slot in tl.static_range(8):
                node = tl.min(
                    tl.where(selected & (rank == slot + 1), idx, width + 1), 0
                )
                nodes = tl.where(options == slot, node, nodes)
            costs = tl.full((128,), 0, tl.int32)
            x = tl.full((128,), 0, tl.int32)
            y = tl.full((128,), 0, tl.int32)
            ties = tl.full((128,), 0, tl.int32)
            for k in tl.static_range(4):
                a = tl.gather(
                    nodes, tl.load(patterns + (2 * k) * 128 + options), axis=0
                )
                b = tl.gather(
                    nodes, tl.load(patterns + (2 * k + 1) * 128 + options), axis=0
                )
                valid = (a <= width) & (b <= width)
                edge = table + (a * (width + 1) + b) * 4
                cost = tl.load(edge, valid, 0)
                cost = tl.where((a <= width) ^ (b <= width), inf, cost)
                costs = tl.minimum(inf, costs + cost)
                x = x ^ tl.load(edge + 1, valid, 0)
                y = y ^ tl.load(edge + 2, valid, 0)
                ties = ties | tl.load(edge + 3, valid, 0)
            best = tl.min(costs, 0)
            winner = costs == best
            first = tl.min(tl.where(winner, options, 128), 0)
            u = tl.sum(tl.where(options == first, x, 0), 0)
            v = tl.sum(tl.where(options == first, y, 0), 0)
            conflict = winner & ((x != u) | (y != v) | (ties != 0))
            failed = failed | (best >= inf) | (tl.max(conflict.to(tl.int32), 0) != 0)
            low = low ^ u
            high = high ^ v
            active = active & (~group)
            count = count - n
        prediction = prediction ^ (low & ((1 << labels) - 1))
        delta = (high.to(tl.uint32).to(tl.uint64) << 32) | low.to(tl.uint32).to(
            tl.uint64
        )
        shift = stop - left
        carry = tl.where(shift < 64, carry >> (shift % 64).to(tl.uint64), 0) ^ (
            delta >> labels.to(tl.uint64)
        )
    tl.store(output + shot, tl.where(failed, -1, prediction))


def _launch(
    data: torch.Tensor,
    pairs: torch.Tensor,
    plan: torch.Tensor,
    patterns: torch.Tensor,
    block: int,
) -> torch.Tensor:
    out = torch.empty(len(data), dtype=torch.int32, device=data.device)
    _match_rows[(len(data),)](data, pairs, plan, patterns, out, block)
    return out
