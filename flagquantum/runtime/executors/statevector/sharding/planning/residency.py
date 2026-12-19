"""Two-rank residency search over dependency cones and contiguous placement."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import groupby
from typing import TYPE_CHECKING

from ...layout import (
    PersistentStatevectorLayoutPlan,
    StatevectorLayoutSegment,
    StatevectorLayoutSwap,
)
from ...program_cache import remap_instruction_qubits

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR, Instruction

    GateRun = tuple[Instruction, ...]


def _path(ir: CircuitIR) -> list[tuple[int, int]]:
    """Return (rank qubit, remaining instructions) for each local interval.

    With one nonresident qubit, the blocked work is exactly the successor
    cone of its first pending use. Executing everything else cannot delay a
    later exchange. Each possible next cone is rooted at a later gate, so
    one reverse traversal suffices for the shortest path over all evictions.
    """
    n = len(ir.instructions)
    uses = [0] * ir.n_wires
    cones = [0] * n
    # Minimize exchanges first, then prefer a one-qubit receive fusion
    # and a larger local interval before the next swap.
    scores = [(0, 0, 0)] * (n + 1)
    choices = [(-1, n)] * (n + 1)

    def choose(mask: int, active: tuple[int, ...]) -> tuple[int, int]:
        best = (n + 1, n + 1, n + 1)
        choice = (-1, n)
        for w, used in enumerate(uses):
            if w in active:
                continue
            pending = mask & used
            if not pending:
                return w, n
            root = (pending & -pending).bit_length() - 1
            if scores[root] < best:
                best = scores[root]
                choice = w, root
        return choice

    for i in reversed(range(n)):
        wires = ir.instructions[i].wires
        bit = 1 << i
        cone = bit
        for w in wires:
            if uses[w]:
                cone |= cones[(uses[w] & -uses[w]).bit_length() - 1]
            uses[w] |= bit
        cones[i] = cone
        choices[i] = choose(cone, wires)
        count, separate, _ = scores[choices[i][1]]
        scores[i] = count + 1, separate + (len(wires) != 1), cone.bit_count()
    mask = (1 << n) - 1
    wire, root = choose(mask, ())
    result = []
    while root != n:
        result.append((wire, mask))
        mask = cones[root]
        wire, root = choices[root]
    result.append((wire, mask))
    return result


def partition(
    ir: CircuitIR, limit: int
) -> tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan] | None:
    """Admit only a strict reduction in the number of exchanges."""
    path = _path(ir)
    if len(path) - 1 >= limit or len(path) < 2:
        return None
    return _materialize(ir, path)


def commuting_runs(
    ir: CircuitIR,
) -> tuple[list[tuple[GateRun, GateRun]], set[int]] | None:
    from itertools import groupby

    layers = []
    runs = iter(groupby(ir.instructions, key=lambda g: g.name == "cx"))
    common = None
    for cx, singles in runs:
        if cx:
            return None
        rotations = tuple(singles)
        fan = tuple(next(runs, (False, ()))[1])
        # Moving a two-qubit operation as if it were a rotation can violate
        # the order on its second qubit.
        if len(fan) < 4 or any(len(g.wires) != 1 for g in rotations):
            return None
        target = fan[0].wires[1]
        if any(g.wires[1] != target for g in fan):
            return None
        controls = {g.wires[0] for g in fan}
        if len(controls) != len(fan):
            return None
        rotated = Counter(g.wires[0] for g in rotations)
        eligible = {w for w in controls if rotated[w] == 1}
        common = eligible if common is None else common & eligible
        if len(common) < 2:
            return None
        layers.append((rotations, fan))
    return (layers, common) if common else None


def _paired(
    ir: CircuitIR, limit: int
) -> tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan] | None:
    """Stream repeated commuting CX runs between two alternating controls.

    A rotation on a control commutes with every other control's CX to the
    common target. Defer it and its CX until the receive. This supplies a
    one-qubit consumer for every exchange, without adding exchanges.
    """
    runs = commuting_runs(ir)
    if runs is None:
        return None
    layers, common = runs
    if not common or len(layers) > limit:
        return None
    pair = sorted(common, reverse=True)[:2]
    gates: list[Instruction] = []
    path = [(pair[0], 0)]
    for j, (rotations, fan) in enumerate(layers):
        wire = pair[j % 2]
        for group in (rotations, fan):
            gates.extend(g for g in group if g.wires[0] != wire)
        path.append((pair[1 - j % 2], len(gates)))
        for group in (rotations, fan):
            gates.extend(g for g in group if g.wires[0] == wire)
    full = (1 << len(gates)) - 1
    intervals = [(w, full ^ ((1 << start) - 1)) for w, start in path]
    return _materialize(replace(ir, instructions=tuple(gates)), intervals)


def _materialize(
    ir: CircuitIR, path: list[tuple[int, int]]
) -> tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan]:
    rank = ir.n_wires - 1
    initial = list(range(ir.n_wires))
    first = path[0][0]
    initial[first], initial[rank] = rank, first
    order = tuple(initial)
    mapping = list(range(ir.n_wires))
    swaps = []
    segments = []
    gates: list[Instruction] = []
    for i, (wire, mask) in enumerate(path):
        start = len(gates)
        if i:
            old = order[path[i - 1][0]]
            new = order[wire]
            swaps.append(StatevectorLayoutSwap(start, new, old, mapping[new], rank))
            mapping[old], mapping[new] = mapping[new], rank
        if i + 1 < len(path):
            mask ^= path[i + 1][1]
        while mask:
            bit = mask & -mask
            gates.append(
                remap_instruction_qubits(ir.instructions[bit.bit_length() - 1], order)
            )
            mask ^= bit
        segments.append(StatevectorLayoutSegment(start, len(gates), tuple(mapping)))
    scheduled = replace(
        ir,
        instructions=tuple(gates),
        metadata={
            **ir.metadata,
            "statevector_dependency_scheduled": True,
            "statevector_dependency_schedule_changed": True,
            "statevector_logical_to_physical_wires": order,
        },
    )
    return (
        scheduled,
        order,
        PersistentStatevectorLayoutPlan(
            ir.n_wires,
            1,
            tuple(range(ir.n_wires)),
            tuple(mapping),
            tuple(swaps),
            tuple(segments),
            sum(rank in g.wires for g in gates),
        ),
    )


def contiguous(
    ir: CircuitIR,
    order: tuple[int, ...],
    plan: PersistentStatevectorLayoutPlan,
    *,
    rank_order: tuple[int, ...] = (),
) -> tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan]:
    """Rename local and rank qubits consistently across all layout boundaries."""
    p, placed, mapped = place_slots(order, plan, rank_order=rank_order)
    if mapped is plan:
        return ir, order, plan
    out = replace(
        ir,
        instructions=tuple(remap_instruction_qubits(g, p) for g in ir.instructions),
        metadata={**ir.metadata, "statevector_logical_to_physical_wires": placed},
    )
    return out, placed, mapped


def place_slots(
    order: tuple[int, ...],
    plan: PersistentStatevectorLayoutPlan,
    *,
    rank_order: tuple[int, ...] = (),
) -> tuple[tuple[int, ...], tuple[int, ...], PersistentStatevectorLayoutPlan]:
    """Place exchange slots before allocating any remapped instructions."""
    counts = Counter(x.local_physical_qubit for x in plan.swaps)
    wire = max(counts, key=lambda w: (counts[w], -w))
    perm = list(range(plan.n_qubits))
    if rank_order:
        perm[-len(rank_order) :] = rank_order
    if wire == 0 and perm == list(range(plan.n_qubits)):
        return tuple(perm), order, plan
    perm[0], perm[wire] = wire, 0
    return _rename(order, plan, tuple(perm))


def joint_slots(
    order: tuple[int, ...], plan: PersistentStatevectorLayoutPlan
) -> tuple[tuple[int, ...], PersistentStatevectorLayoutPlan]:
    """Promote a repeated joint boundary without displacing any direct cuts."""
    groups = Counter(
        tuple(sorted(x.local_physical_qubit for x in boundary))
        for _, boundary in groupby(plan.swaps, key=lambda x: x.before_instruction)
    )
    # Keep axis zero fixed for single exchanges and half-shard pipelines.
    fixed = max((len(g) for g in groups if g == tuple(range(len(g)))), default=1)
    prefix = tuple(range(fixed))
    choices = [
        g
        for g in groups
        if fixed < len(g) <= plan.rank_bits
        and g[:fixed] == prefix
        and len(set(g)) == len(g)
    ]
    if not choices:
        return order, plan
    # Prefer frequently reused cuts and eliminate the shortest contiguous
    # runs first. Moving a low address bit can otherwise slow sector copies.
    best = max(choices, key=lambda g: (groups[g], g[-1], len(g)))
    perm = list(range(plan.n_qubits))
    # Keep displaced exchange axes out of the low address bits whenever
    # a spare middle axis can complete the permutation instead.
    used = {w for group in groups for w in group}
    local = plan.n_qubits - plan.rank_bits
    unused = iter(w for w in range(len(best), local - 5) if w not in used)
    displaced = (w for w in range(len(best)) if w not in best)
    for axis in best:
        if axis < len(best):
            continue
        slot = next(displaced)
        middle = next(unused, axis) if slot in used and axis >= local - 5 else axis
        perm[axis] = slot
        perm[slot] = middle
        if middle != axis:
            perm[middle] = axis
    _, placed, mapped = _rename(order, plan, tuple(perm))
    return placed, mapped


def widen_runs(
    order: tuple[int, ...], plan: PersistentStatevectorLayoutPlan
) -> tuple[tuple[int, ...], PersistentStatevectorLayoutPlan]:
    """Keep the lowest five address bits free of strided sector copies."""
    local = plan.n_qubits - plan.rank_bits
    used = {x.local_physical_qubit for x in plan.swaps}
    # Reserve the full direct prefix. Only use slots absent from every
    # exchange, so a displaced axis cannot shorten another sector run.
    free = [w for w in range(plan.rank_bits, local - 5) if w not in used]
    perm = list(range(plan.n_qubits))
    for axis in reversed(range(local - 5, local)):
        if axis in used and free:
            slot = free.pop()
            perm[slot], perm[axis] = axis, slot
    if perm == list(range(plan.n_qubits)):
        return order, plan
    _, placed, mapped = _rename(order, plan, tuple(perm))
    return placed, mapped


def _rename(
    order: tuple[int, ...], plan: PersistentStatevectorLayoutPlan, p: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...], PersistentStatevectorLayoutPlan]:
    inverse = tuple(p.index(i) for i in range(len(p)))

    def conjugate(mapping: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(p[mapping[w]] for w in inverse)

    placed = tuple(p[w] for w in order)
    mapped = replace(
        plan,
        final_logical_to_physical=conjugate(plan.final_logical_to_physical),
        swaps=tuple(
            replace(
                x,
                local_logical_qubit=p[x.local_logical_qubit],
                sharded_logical_qubit=p[x.sharded_logical_qubit],
                local_physical_qubit=p[x.local_physical_qubit],
                sharded_physical_qubit=p[x.sharded_physical_qubit],
            )
            for x in plan.swaps
        ),
        segments=tuple(
            replace(x, logical_to_physical=conjugate(x.logical_to_physical))
            for x in plan.segments
        ),
    )
    return p, placed, mapped
