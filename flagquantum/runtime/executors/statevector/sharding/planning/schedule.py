"""Alternative dependency schedules for an entire fixed-layout interval."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR, Instruction
    from flagquantum.simulation.statevector.triton.cut import _Frontier

    from ...layout import PersistentStatevectorLayoutPlan
    from .cost import ShardCost

Groups = tuple[tuple[int, ...], ...]


@lru_cache(maxsize=64)
def factor_frontier(bits: Groups) -> _Frontier:
    """Share read-only edges across cut scoring and alternate tile widths.

    Each traversal copies the indegree vector before consuming its own edges.
    Keys contain only qubit positions, never parameters or device tensors.
    """
    from flagquantum.simulation.statevector.triton.cut import _frontier, _Step

    graph = _frontier(tuple(_Step(2, b, i, False) for i, b in enumerate(bits)))
    # All prefixes examine the same successors in critical-path order.
    for children in graph.successors:
        if len(children) > 1:
            children.sort(key=graph.height.__getitem__, reverse=True)
    return graph


def fused_schedule(
    bits: Groups, prior: Groups, model: ShardCost, missing: frozenset[int]
) -> Groups:
    """Use a bounded set of critical-path and address-order tie breaks.

    A connector is available if both its immediate parents are ready.
    Selecting adjacent parents greedily can strand a single pair for the
    rest of a layer. Explore both directions and keep the prior on ties.
    """

    if len(prior) < 4 or 9 in missing:
        return prior
    graph = factor_frontier(bits)
    if sum(bool(x) for x in graph.bridges) < 2:
        return prior
    best = prior
    score = model.schedule(prior, bits, missing)
    for direction in (1, -1):
        for layout in (False, True):
            degree = graph.indegree.copy()
            ready = {i for i, d in enumerate(degree) if not d}
            result = []
            priority = [
                (-graph.height[i], direction * (graph.masks[i] if layout else i))
                for i in range(len(bits))
            ]
            while ready:
                pairs = sorted(
                    (i for i in ready if len(bits[i]) == 2), key=priority.__getitem__
                )
                candidates = [
                    (a, b, c)
                    for i in pairs
                    for a, b, c in graph.bridges[i]
                    if a in ready and b in ready
                ]
                candidates.sort(key=lambda x: priority[x[2]])
                chosen = []
                for a, b, c in candidates:
                    for x, y, z in candidates:
                        if a not in (x, y) and b not in (x, y):
                            chosen = [a, b, x, y, c, z]
                            break
                    if chosen:
                        break
                if not chosen:
                    chosen = pairs[:4]
                    if len(chosen) < 4:
                        singles = [i for i in ready if len(bits[i]) == 1]
                        if singles:
                            chosen.append(min(singles))
                result.append(tuple(chosen))
                for i in chosen:
                    ready.remove(i)
                    for j in graph.successors[i]:
                        degree[j] -= 1
                        if not degree[j]:
                            ready.add(j)
            proposal = tuple(result)
            if len(proposal) <= len(best):
                estimate = model.schedule(proposal, bits, missing)
                if estimate < score:
                    best, score = proposal, estimate
    return best


def _balance_cut(
    gates: tuple[Instruction, ...], evicted: int, depth: int
) -> tuple[tuple[Instruction, ...], tuple[Instruction, ...]]:
    """Retain the depth prefix and the complete causal cone of the eviction."""
    levels: dict[int, int] = {}
    heights = []
    for gate in gates:
        level = 1 + max(levels.get(w, 0) for w in gate.wires)
        heights.append(level)
        for wire in gate.wires:
            levels[wire] = level
    threshold = max(heights) * depth // 16
    needed = {evicted}
    left = []
    right = []
    for gate, height in zip(reversed(gates), reversed(heights), strict=True):
        if height <= threshold or not needed.isdisjoint(gate.wires):
            left.append(gate)
            needed.update(gate.wires)
        else:
            right.append(gate)
    return tuple(reversed(left)), tuple(reversed(right))


def rebalance(
    ir: CircuitIR, plan: PersistentStatevectorLayoutPlan
) -> tuple[CircuitIR, PersistentStatevectorLayoutPlan]:
    """Move independent work across a single transpose without adding traffic.

    Preserve the gate on the incoming qubit as the first operation of the
    second interval. Only shared circuit information may affect this choice.
    """
    if (
        len(plan.swaps) != 1
        or len(plan.segments) != 2
        or not 64 <= len(ir.instructions) <= 512
    ):
        return ir, plan
    from .cost import ShardCost
    from .partition import _factors, schedule
    from .policy import is_matrix_gate

    swap = plan.swaps[0]
    before, after = plan.segments
    cut = swap.before_instruction
    entry = ir.instructions[cut]
    if entry.wires != (swap.sharded_logical_qubit,) or any(
        not is_matrix_gate(g) for g in ir.instructions
    ):
        return ir, plan
    left = ir.instructions[:cut]
    right = ir.instructions[cut + 1 :]
    if not left or not right:
        return ir, plan
    local = ir.n_wires - 1
    model = ShardCost(local, state_dtype=getattr(torch, ir.dtype))

    def cost(
        gates: tuple[Instruction, ...], mapping: tuple[int, ...]
    ) -> tuple[int, float]:
        word = tuple(
            tuple(local - 1 - mapping[w] for w in gate.wires) for gate in gates
        )
        factors, _ = _factors(word)
        bits = tuple(factors)
        # Score the schedules actually available to the partitioner.
        # Do not use local manifest availability for a collective decision.
        order = min(
            (
                schedule(bits, 8, bridges=True),
                schedule(bits, 8),
                schedule(bits, 6),
                schedule(bits, 4),
            ),
            key=lambda g: model.schedule(g, bits),
        )
        order = fused_schedule(bits, order, model, frozenset())
        return len(order), model.schedule(order, bits)

    def score(
        a: tuple[Instruction, ...], b: tuple[Instruction, ...]
    ) -> tuple[int, float]:
        x, xc = cost(a, before.logical_to_physical)
        y, yc = cost(b, after.logical_to_physical)
        return x + y, xc + yc

    passes, estimate = score(left, right)
    best = None
    # Probe the middle of the interval more closely where both sides
    # normally have enough ready factors to fill a wide tile.
    seen = {cut}
    for depth in (4, 6, 7, 8, 9, 10, 12, 14):
        prefix, deferred = _balance_cut(left, swap.local_logical_qubit, depth)
        if len(prefix) in seen or len(prefix) < 9:
            continue
        seen.add(len(prefix))
        tail = deferred + right
        count, candidate = score(prefix, tail)
        if count <= passes and candidate < estimate:
            best = prefix, tail
            passes, estimate = count, candidate
    if best is None:
        return ir, plan
    prefix, tail = best
    split = len(prefix)
    return replace(ir, instructions=(*prefix, entry, *tail)), replace(
        plan,
        swaps=(replace(swap, before_instruction=split),),
        segments=(
            replace(before, stop_instruction=split),
            replace(after, start_instruction=split),
        ),
    )


def path_schedule(
    bits: Groups, prior: Groups, model: ShardCost, missing: frozenset[int]
) -> tuple[Groups, Groups]:
    """Fill two AB,CD -> BC lanes, including partially occupied paths.

    Synthetic indices refer only to identity factors. They never participate
    in the dependency graph. Score the complete interval, including all
    padding and any newly exposed tails, before changing the plan.
    """

    if model.local_bits < 11 or 9 in missing or len(prior) < 2:
        return prior, ()
    graph = factor_frontier(bits)
    best: tuple[Groups, Groups] = prior, ()
    score = model.schedule(prior, bits, missing)
    for limit in (4, len(bits)):
        degree = graph.indegree.copy()
        ready = {i for i, d in enumerate(degree) if not d}
        pads: list[tuple[int, ...]] = []
        result = []
        while ready:
            pairs = sorted(
                (i for i in ready if len(bits[i]) == 2),
                key=lambda i: (-graph.height[i], i),
            )
            group: tuple[int, ...] = ()
            if pairs and len(pairs) <= limit:
                group = _path_group(
                    bits,
                    _connectors(bits, graph, degree, pairs),
                    pairs,
                    pads,
                    model.local_bits,
                )
            if not group:
                group = tuple(pairs[:4])
                if len(group) < 4:
                    single = min((i for i in ready if len(bits[i]) == 1), default=None)
                    if single is not None:
                        group += (single,)
            result.append(group)
            for i in group:
                if i >= len(bits):
                    continue
                ready.remove(i)
                for j in graph.successors[i]:
                    degree[j] -= 1
                    if not degree[j]:
                        ready.add(j)
        if len(result) >= len(prior):
            continue
        proposal = tuple(result)
        estimate = model.schedule(proposal, bits + tuple(pads), missing)
        if estimate < score:
            best, score = (proposal, tuple(pads)), estimate
    return best


_Path = tuple[int | None, int | None, int]
_Choices = dict[int, list[tuple[_Path, set[int]]]]


def _connectors(
    bits: Groups, graph: _Frontier, degree: list[int], pairs: list[int]
) -> _Choices:
    """Resolve ready parents once across all priority orders of this frontier."""
    owners = {b: i for i in pairs for b in bits[i]}
    choices: _Choices = {}
    for i in pairs:
        options = []
        for child in graph.successors[i]:
            if len(bits[child]) != 2:
                continue
            x, y = bits[child]
            a, b = owners.get(x), owners.get(y)
            # The edge from i already accounts for one ready parent.
            # The other qubit may be idle or blocked by an intervening gate.
            other = b if a == i else a
            if other is None:
                if degree[child] != 1:
                    continue
                wires = {x, y, *bits[i]}
            else:
                if (
                    other == i
                    or degree[child] != 2
                    or child not in graph.successors[other]
                ):
                    continue
                wires = {*bits[i], *bits[other]}
            options.append(((a, b, child), wires))
        if options:
            choices[i] = options
    return choices


def _path_group(
    bits: Groups,
    choices: _Choices,
    pairs: list[int],
    pads: list[tuple[int, ...]],
    local: int,
) -> tuple[int, ...]:
    """A sole remaining parent may use an idle qubit as its partner."""
    paths: list[tuple[int | None, int | None, int | None]] = []
    occupied: set[int] = set()
    for i in pairs:
        for path, wires in choices.get(i, ()):
            if occupied.isdisjoint(wires):
                paths.append(path)
                occupied.update(wires)
                break
        if len(paths) == 2:
            break
    if not paths:
        return ()
    if len(paths) == 1:
        rest = [i for i in pairs if occupied.isdisjoint(bits[i])][:2]
        for i in rest:
            occupied.update(bits[i])
        paths.append(
            (rest[0] if rest else None, rest[1] if len(rest) == 2 else None, None)
        )

    # Leave five low address bits available for contiguous warp accesses
    # when possible. The high bit must remain the last choice for half replay.
    free = (
        b for b in (*range(5, local - 1), 3, 4, 0, 1, 2, local - 1) if b not in occupied
    )

    def pad(pair: tuple[int, int]) -> int:
        pads.append(pair)
        return len(bits) + len(pads) - 1

    outer = []
    inner = []
    for a, b, c in paths:
        for j, parent in enumerate((a, b)):
            if parent is None:
                link = bits[c][j] if c is not None else next(free)
                other = next(free)
                parent = pad((other, link) if j == 0 else (link, other))
            outer.append(parent)
        if c is None:

            def axes(i: int) -> tuple[int, ...]:
                return bits[i] if i < len(bits) else pads[i - len(bits)]

            c = pad((axes(outer[-2])[1], axes(outer[-1])[0]))
        inner.append(c)
    return tuple(outer + inner)
