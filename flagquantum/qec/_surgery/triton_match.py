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
def _component(
    selected,
    rank,
    idx,
    width,
    table,
    patterns,
    slots: tl.constexpr,
):
    inf = 1073741823
    lanes: tl.constexpr = 128
    pattern = tl.arange(0, lanes)
    nodes = tl.full((lanes,), 0, tl.int32)
    for slot in tl.static_range(slots):
        node = tl.min(tl.where(selected & (rank == slot + 1), idx, width + 1), 0)
        nodes = tl.where(pattern == slot, node, nodes)
    # With ten slots, pair slot 9 with each of 0..8 and substitute
    # slot 8 for its partner in the 105 patterns. Keeping each group
    # at 128 lanes avoids reserving a wide vector for small components.
    optimum = tl.full((), inf, tl.int32)
    low = tl.full((), 0, tl.int32)
    high = tl.full((), 0, tl.int32)
    ambiguous = tl.full((), 0, tl.int1)
    for partner in range(9 if slots == 10 else 1):
        costs = tl.full((lanes,), 0, tl.int32)
        x = tl.full((lanes,), 0, tl.int32)
        y = tl.full((lanes,), 0, tl.int32)
        ties = tl.full((lanes,), 0, tl.int32)
        for k in tl.static_range(slots // 2):
            if slots == 10 and k == 4:
                a = tl.gather(nodes, pattern * 0 + partner, axis=0)
                b = tl.gather(nodes, tl.full((lanes,), 9, tl.int32), axis=0)
            else:
                i = tl.load(patterns + (2 * k) * 128 + pattern)
                j = tl.load(patterns + (2 * k + 1) * 128 + pattern)
                if slots == 10:
                    i = tl.where(i == partner, 8, i)
                    j = tl.where(j == partner, 8, j)
                a = tl.gather(nodes, i, axis=0)
                b = tl.gather(nodes, j, axis=0)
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
        first = tl.min(tl.where(winner, pattern, lanes), 0)
        u = tl.sum(tl.where(pattern == first, x, 0), 0)
        v = tl.sum(tl.where(pattern == first, y, 0), 0)
        conflict = winner & ((x != u) | (y != v) | (ties != 0))
        tied = tl.max(conflict.to(tl.int32), 0) != 0
        disagrees = (low != u) | (high != v)
        ambiguous = tl.where(
            best < optimum, tied, ambiguous | ((best == optimum) & (tied | disagrees))
        )
        low = tl.where(best < optimum, u, low)
        high = tl.where(best < optimum, v, high)
        optimum = tl.minimum(optimum, best)
    return low, high, (optimum >= inf) | ambiguous


@triton.jit
def _match_rows(
    data: tl.tensor,
    pairs: tl.tensor,
    plan: tl.tensor,
    patterns: tl.tensor,
    output: tl.tensor,
    block: tl.constexpr,
    retry: tl.constexpr,
) -> None:
    shot = tl.program_id(0)
    if retry:
        if tl.load(output + shot) != -2:
            return
    stride = tl.load(plan)
    labels = tl.load(plan + 1)
    cuts = tl.load(plan + 2)
    idx = tl.arange(0, block)
    prediction = tl.full((), 0, tl.int32)
    carry = tl.full((), 0, tl.uint64)
    failed = tl.full((), 0, tl.int1)
    failure_code = tl.full((), -1, tl.int32)
    w = tl.full((), 0, tl.int32)
    while (w < cuts) & (~failed):
        cut = plan + 3 + 4 * w
        w += 1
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
            if not retry:
                # A size overflow ends this pass. Only nine or ten
                # defects are eligible for a second pass on the device.
                failure_code = tl.where((n > 8) & (n <= 10), -2, -1)
                failed = failed | (n > 8)
            else:
                failed = failed | (n > 10)
            # Odd components get one boundary endpoint. Remaining padding
            # slots must pair only with one another at zero cost.
            selected = group | ((idx == width) & ((n % 2) == 1))
            if n <= 2:
                # One defect plus the boundary or two defects have only
                # one possible pairing. The path itself can still be tied.
                a = tl.min(tl.where(selected, idx, width), 0)
                b = tl.max(tl.where(selected, idx, 0), 0)
                edge = table + (a * (width + 1) + b) * 4
                u = tl.load(edge + 1)
                v = tl.load(edge + 2)
                unresolved = (tl.load(edge) >= 1073741823) | (tl.load(edge + 3) != 0)
            else:
                # Compact only the active slots instead of sorting the
                # full window. All candidate lanes gather from this same vector.
                rank = tl.cumsum(selected.to(tl.int32), 0)
                if retry and n > 8:
                    u, v, unresolved = _component(
                        selected, rank, idx, width, table, patterns, 10
                    )
                else:
                    u, v, unresolved = _component(
                        selected, rank, idx, width, table, patterns, 8
                    )
            failed = failed | unresolved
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
    tl.store(output + shot, tl.where(failed, failure_code, prediction))


def _launch(
    data: torch.Tensor,
    pairs: torch.Tensor,
    plan: torch.Tensor,
    patterns: torch.Tensor,
    block: int,
) -> torch.Tensor:
    out = torch.empty(len(data), dtype=torch.int32, device=data.device)
    # Both launches share the current stream. No host count or index
    # compaction is needed to replay the original packed rows.
    grid = (len(data),)
    _match_rows[grid](data, pairs, plan, patterns, out, block, False)
    _match_rows[grid](data, pairs, plan, patterns, out, block, True)
    return out
