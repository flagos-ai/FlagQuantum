"""Optional Triton kernel for bounded minimum-weight matching on packed rows."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import triton
import triton.language as tl

from flagquantum.compute.local.pytorch import cuda_device_capability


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


@triton.jit  # type: ignore[untyped-decorator]
def _index(
    a: tl.tensor, b: tl.tensor, width: tl.tensor, packed: tl.tensor
) -> tl.tensor:
    end = tl.maximum(a, b)
    return tl.where(
        packed, end * (end + 1) // 2 + tl.minimum(a, b), a * (width + 1) + b
    )


@triton.jit  # type: ignore[untyped-decorator]
def _frame(x: tl.tensor, y: tl.tensor) -> tl.tensor:
    return x.to(tl.uint32).to(tl.uint64) | (y.to(tl.uint32).to(tl.uint64) << 32)


@triton.jit  # type: ignore[untyped-decorator]
def _differences(table: tl.tensor, tag: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    # Wide XORs live after the pair table, relative to this cut.
    ptr = table - tag * 4
    lo = tl.load(ptr, tag < -1, 0)
    hi = tl.load(ptr + 1, tag < -1, 0)
    first = tl.where(tag < -1, _frame(lo, hi), tag.to(tl.uint64))
    second = _frame(tl.load(ptr + 2, tag < -1, 0), tl.load(ptr + 3, tag < -1, 0))
    return first, second


@triton.jit  # type: ignore[untyped-decorator]
def _union(
    base: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    other: tl.tensor,
    x: tl.tensor,
    y: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor]:
    # Insert the other three frames relative to base. Zero denotes the
    # representative itself. Never drop a fourth frame silently.
    offset = base ^ other
    overflow = tl.full((), 0, tl.int1)
    for k in tl.static_range(3):
        if k == 0:
            value = offset
        elif k == 1:
            value = offset ^ x
        else:
            value = offset ^ y
        add = (value != 0) & (value != first) & (value != second)
        overflow = overflow | (add & (second != 0))
        second = tl.where(add & (first != 0), value, second)
        first = tl.where(add & (first == 0), value, first)
    return first, second, overflow


@triton.jit  # type: ignore[untyped-decorator]
def _component(
    selected: tl.tensor,
    rank: tl.tensor,
    idx: tl.tensor,
    width: tl.tensor,
    table: tl.tensor,
    packed: tl.tensor,
    patterns: tl.tensor,
    count: tl.tensor,
    slots: tl.constexpr,
    dual: tl.constexpr = False,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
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
    # Twelve slots repeat this construction: remove slot 11 and its
    # partner first, replacing that partner with slot 10 in the ten-slot
    # matching. Each of the 11 * 9 * 105 matchings has a unique decomposition.
    optimum = tl.full((), inf, tl.int32)
    low = tl.full((), 0, tl.int32)
    high = tl.full((), 0, tl.int32)
    ambiguous = tl.full((), 0, tl.int1)
    difference = tl.full((), 0, tl.uint64)
    second = tl.full((), 0, tl.uint64)
    # Compile a single matching body per pass. Unused high pairs
    # (8, 9) and (10, 11) stay in padding and contribute zero.
    groups = tl.where(count > 8, 9, 1)
    if slots >= 12:
        groups = tl.where(count > 10, 99, groups)
    if slots == 14:
        # Choose the partner of slot 13, then solve the remaining
        # twelve slots. Slot 12 takes its partner's place.
        groups = tl.where(count > 12, 1287, groups)
    group = tl.full((), 0, tl.int32)
    while group < (1 if slots == 8 else groups):
        partner = tl.where(count > 8, group % 9, 8)
        outer = tl.where(count > 10, group // 9 % 11, 10)
        last = tl.where(count > 12, group // 99, 12)
        costs = tl.full((lanes,), 0, tl.int32)
        x = tl.full((lanes,), 0, tl.int32)
        y = tl.full((lanes,), 0, tl.int32)
        ties = tl.full((lanes,), 0, tl.int32)
        repeated = tl.full((lanes,), 0, tl.int1)
        for k in tl.static_range(slots // 2):
            if k == 6:
                i = tl.full((lanes,), 0, tl.int32) + last
                j = tl.full((lanes,), 13, tl.int32)
            elif k == 5:
                i = tl.full((lanes,), 0, tl.int32) + outer
                j = tl.full((lanes,), 11, tl.int32)
            else:
                if k == 4:
                    i = tl.full((lanes,), 0, tl.int32) + partner
                    j = tl.full((lanes,), 9, tl.int32)
                else:
                    i = tl.load(patterns + (2 * k) * 128 + pattern)
                    j = tl.load(patterns + (2 * k + 1) * 128 + pattern)
                    if slots >= 10:
                        i = tl.where(i == partner, 8, i)
                        j = tl.where(j == partner, 8, j)
                if slots >= 12:
                    i = tl.where(i == outer, 10, i)
                    j = tl.where(j == outer, 10, j)
            if slots == 14 and k < 6:
                i = tl.where(i == last, 12, i)
                j = tl.where(j == last, 12, j)
            a = tl.gather(nodes, i, axis=0)
            b = tl.gather(nodes, j, axis=0)
            valid = (a <= width) & (b <= width)
            edge = table + _index(a, b, width, packed) * 4
            cost = tl.load(edge, valid, 0)
            cost = tl.where((a <= width) ^ (b <= width), inf, cost)
            costs = tl.minimum(inf, costs + cost)
            x = x ^ tl.load(edge + 1, valid, 0)
            y = y ^ tl.load(edge + 2, valid, 0)
            tag = tl.load(edge + 3, valid, 0)
            if dual:
                # Independent edge choices with unequal nonzero deltas
                # generate at least four distinct XOR combinations.
                repeated = repeated | ((ties != 0) & (tag != 0))
                extra = (ties != 0) & (tag != 0) & (ties != tag)
                ties = tl.where(extra, -1, tl.where(tag != 0, tag, ties))
            else:
                ties = ties | tag
        best = tl.min(costs, 0)
        winner = costs == best
        first = tl.min(tl.where(winner, pattern, lanes), 0)
        u = tl.sum(tl.where(pattern == first, x, 0), 0)
        v = tl.sum(tl.where(pattern == first, y, 0), 0)
        if dual:
            # Find the two largest distinct nonzero differences across
            # all winning lanes. Reject any remaining nonzero difference.
            anchor = _frame(u, v)
            x1, x2 = _differences(table, ties)
            a = _frame(x, y) ^ anchor
            b = a ^ x1
            c = a ^ x2
            d = tl.max(tl.where(winner, tl.maximum(a, tl.maximum(b, c)), 0), 0)
            a = tl.where(a == d, 0, a)
            b = tl.where(b == d, 0, b)
            c = tl.where(c == d, 0, c)
            e = tl.max(tl.where(winner, tl.maximum(a, tl.maximum(b, c)), 0), 0)
            # Two independently chosen three-frame edges have at least
            # four XOR outcomes, even when their tags are identical.
            extra = (ties == -1) | (repeated & (x2 != 0))
            extra = (
                extra
                | ((a != 0) & (a != e))
                | ((b != 0) & (b != e))
                | ((c != 0) & (c != e))
            )
            tied = tl.max((winner & extra).to(tl.int32), 0) != 0
            merged, more, disagrees = _union(
                _frame(low, high), difference, second, anchor, d, e
            )
            difference = tl.where(
                best < optimum, d, tl.where(best == optimum, merged, difference)
            )
            second = tl.where(
                best < optimum, e, tl.where(best == optimum, more, second)
            )
        else:
            conflict = winner & ((x != u) | (y != v) | (ties != 0))
            tied = tl.max(conflict.to(tl.int32), 0) != 0
            disagrees = (low != u) | (high != v)
        ambiguous = tl.where(
            best < optimum, tied, ambiguous | ((best == optimum) & (tied | disagrees))
        )
        low = tl.where(best < optimum, u, low)
        high = tl.where(best < optimum, v, high)
        optimum = tl.minimum(optimum, best)
        group += 1
    return low, high, difference, second, (optimum >= inf) | ambiguous


@triton.jit  # type: ignore[untyped-decorator]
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
        packed = offset < 0
        table = pairs + tl.where(packed, -offset - 1, offset) * 4
        byte = tl.load(data + shot * stride + (left + idx) // 8, idx < width, 0).to(
            tl.int32
        )
        fired = ((byte >> (idx % 8)) & 1) != 0
        flips = ((carry >> (idx % 64).to(tl.uint64)) & 1) != 0
        active = fired ^ ((idx < 64) & flips)
        components = tl.load(
            table + _index(idx, idx, width, packed) * 4 + 3, idx < width, 0
        )
        count = tl.sum(active.to(tl.int32), 0)
        failed = failed | (count > 32)
        low = tl.full((), 0, tl.int32)
        high = tl.full((), 0, tl.int32)
        while (count > 0) & (~failed):
            root = tl.min(tl.where(active, components, width), 0)
            group = active & (components == root)
            n = tl.sum(group.to(tl.int32), 0)
            if not retry:
                # A size overflow ends this pass. Only nine to fourteen
                # defects are eligible for a second pass on the device.
                failure_code = tl.where((n > 8) & (n <= 14), -2, -1)
                failed = failed | (n > 8)
            else:
                failed = failed | (n > 14)
            # Odd components get one boundary endpoint. Remaining padding
            # slots must pair only with one another at zero cost.
            selected = group | ((idx == width) & ((n % 2) == 1))
            if n <= 2:
                # One defect plus the boundary or two defects have only
                # one possible pairing. The path itself can still be tied.
                a = tl.min(tl.where(selected, idx, width), 0)
                b = tl.max(tl.where(selected, idx, 0), 0)
                edge = table + _index(a, b, width, packed) * 4
                u = tl.load(edge + 1)
                v = tl.load(edge + 2)
                unresolved = (tl.load(edge) >= 1073741823) | (tl.load(edge + 3) != 0)
            else:
                # Compact only the active slots instead of sorting the
                # full window. All candidate lanes gather from this same vector.
                rank = tl.cumsum(selected.to(tl.int32), 0)
                u, v, _, _, unresolved = _component(
                    selected,
                    rank,
                    idx,
                    width,
                    table,
                    packed,
                    patterns,
                    n,
                    14 if retry else 8,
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


@triton.jit  # type: ignore[untyped-decorator]
def _advance(
    state: tl.tensor,
    fired: tl.tensor,
    components: tl.tensor,
    idx: tl.tensor,
    width: tl.tensor,
    shift: tl.tensor,
    labels: tl.tensor,
    table: tl.tensor,
    packed: tl.tensor,
    patterns: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    carry = state >> labels.to(tl.uint64)
    flips = ((carry >> (idx % 64).to(tl.uint64)) & 1) != 0
    active = fired ^ ((idx < 64) & flips)
    count = tl.sum(active.to(tl.int32), 0)
    failed = count > 32
    remaining = tl.where(shift < 64, carry >> (shift % 64).to(tl.uint64), 0)
    base = (state & ((1 << labels) - 1).to(tl.uint64)) | (
        remaining << labels.to(tl.uint64)
    )
    difference = tl.full((), 0, tl.uint64)
    second = tl.full((), 0, tl.uint64)
    while (count > 0) & (~failed):
        root = tl.min(tl.where(active, components, width), 0)
        group = active & (components == root)
        n = tl.sum(group.to(tl.int32), 0)
        selected = group | ((idx == width) & ((n % 2) == 1))
        rank = tl.cumsum(selected.to(tl.int32), 0)
        lo, hi, delta, alternate, overflow = _component(
            selected, rank, idx, width, table, packed, patterns, n, 12, True
        )
        # Independent components combine by XOR, not by set union.
        extra = (
            (delta != 0)
            & (difference != 0)
            & ((delta != difference) | (second != 0) | (alternate != 0))
        )
        second = second | alternate
        failed = failed | overflow | extra | (n > 12)
        difference = difference | delta
        base = base ^ _frame(lo, hi)
        active = active & (~group)
        count = count - n
    return base, difference, second, failed


@triton.jit  # type: ignore[untyped-decorator]
def _replay_ties(
    data: tl.tensor,
    pairs: tl.tensor,
    plan: tl.tensor,
    patterns: tl.tensor,
    output: tl.tensor,
    block: tl.constexpr,
) -> None:
    shot = tl.program_id(0)
    if tl.load(output + shot) != -1:
        return
    cuts = tl.load(plan + 2)
    if cuts == 1:
        return
    stride = tl.load(plan)
    labels = tl.load(plan + 1)
    idx = tl.arange(0, block)
    state = tl.full((), 0, tl.uint64)
    delta = tl.full((), 0, tl.uint64)
    alternate = tl.full((), 0, tl.uint64)
    failed = tl.full((), 0, tl.int1)
    w = tl.full((), 0, tl.int32)
    while (w < cuts) & (~failed):
        cut = plan + 3 + 4 * w
        left = tl.load(cut)
        shift = tl.load(cut + 1) - left
        width = tl.load(cut + 2) - left
        offset = tl.load(cut + 3)
        packed = offset < 0
        table = pairs + tl.where(packed, -offset - 1, offset) * 4
        byte = tl.load(data + shot * stride + (left + idx) // 8, idx < width, 0).to(
            tl.int32
        )
        fired = ((byte >> (idx % 8)) & 1) != 0
        components = tl.load(
            table + _index(idx, idx, width, packed) * 4 + 3, idx < width, 0
        )
        # Reuse the same compiled window body for all incoming states.
        base = tl.full((), 0, tl.uint64)
        diff = tl.full((), 0, tl.uint64)
        more = tl.full((), 0, tl.uint64)
        branch = tl.full((), 0, tl.int32)
        while branch <= (delta != 0).to(tl.int32) + (alternate != 0).to(tl.int32):
            current = tl.where(branch == 0, state, state ^ delta)
            current = tl.where(branch == 2, state ^ alternate, current)
            value, change, extra, bad = _advance(
                current,
                fired,
                components,
                idx,
                width,
                shift,
                labels,
                table,
                packed,
                patterns,
            )
            merged, third, overflow = _union(base, diff, more, value, change, extra)
            more = tl.where(branch == 0, extra, third)
            failed = failed | bad | ((branch != 0) & overflow)
            base = tl.where(branch == 0, value, base)
            diff = tl.where(branch == 0, change, merged)
            branch += 1
        state = base
        delta = diff
        alternate = more
        w += 1
    if (~failed) & (delta == 0):
        tl.store(output + shot, state.to(tl.int32))


def _launch(
    data: torch.Tensor,
    pairs: torch.Tensor,
    plan: torch.Tensor,
    patterns: torch.Tensor,
    block: int,
) -> torch.Tensor:
    out = torch.empty(len(data), dtype=torch.int32, device=data.device)
    # All launches share the current stream. No host count or index
    # compaction is needed to replay the original packed rows.
    grid = (len(data),)
    # The 512-slot Hopper path spends much of its time in cross-warp
    # reductions. Keep the default launch geometry on other targets.
    warps = 4
    if (
        block == 512
        and data.is_cuda
        and torch.version.cuda is not None
        and cuda_device_capability(data.device) == (9, 0)
    ):
        warps = 2
    _match_rows[grid](data, pairs, plan, patterns, out, block, False, num_warps=warps)
    _match_rows[grid](data, pairs, plan, patterns, out, block, True, num_warps=warps)
    # A single cut has no later window in which tied frames can merge.
    # Use plan metadata to avoid compiling a no-op kernel or reading the GPU.
    if plan.numel() > 7:
        _replay_ties[grid](data, pairs, plan, patterns, out, block, num_warps=warps)
    return out


@triton.jit  # type: ignore[untyped-decorator]
def _pack_view(
    data: tl.tensor,
    sources: tl.tensor,
    output: tl.tensor,
    stride: tl.tensor,
    width: tl.tensor,
    block: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    offsets = tl.arange(0, block)
    source = tl.load(sources + offsets, offsets < width, -1)
    byte = tl.load(data + row * stride + source // 8, source >= 0, 0)
    bits = ((byte.to(tl.int32) >> (source % 8)) & 1) << (offsets % 8)
    packed = tl.sum(tl.reshape(bits, (block // 8, 8)), 1)
    dst = tl.arange(0, block // 8)
    tl.store(output + row * (width // 8) + dst, packed, dst < width // 8)


def _project(data: torch.Tensor, sources: torch.Tensor) -> torch.Tensor:
    """Gather packed detector bits, leaving the original retry rows untouched."""
    width = sources.numel()
    out = data.new_empty((len(data), width // 8))
    _pack_view[(len(data),)](
        data, sources, out, data.stride(0), width, triton.next_power_of_2(width)
    )
    return out
