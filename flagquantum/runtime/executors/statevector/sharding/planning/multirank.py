"""Bounded dependency search for two or three rank-address bits."""

from __future__ import annotations

import os
from bisect import insort
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import cached_property
from heapq import nsmallest
from itertools import combinations, groupby
from threading import local as thread_local
from typing import TYPE_CHECKING

from flagquantum.simulation.statevector.adjoint import _is_diagonal_instruction

from ...environment import get_bool
from ...layout import (
    PersistentStatevectorLayoutPlan,
    StatevectorLayoutSegment,
    StatevectorLayoutSwap,
    plan_persistent_statevector_layout,
)
from ...program_cache import remap_instruction_qubits
from ..communication.topology import joint_cost
from .cost import ShardCost
from .policy import is_matrix_gate

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR, Instruction

    from ..communication.topology import Candidate

    Geometry = tuple[tuple[int, ...], PersistentStatevectorLayoutPlan]


@dataclass(frozen=True)
class _State:
    ranks: tuple[int, ...]
    remaining: int
    parent: _State | None = None


_WIDTH = 8


@dataclass(frozen=True)
class _Dependencies:
    uses: list[int]
    cones: list[int]
    serial: list[_State]
    grouped: list[_State]
    ir: CircuitIR
    bits: int

    @cached_property
    def backward(self) -> _Dependencies:
        """Share reverse cones only for the lifetime of this placement search."""
        return _dependencies(
            replace(self.ir, instructions=self.ir.instructions[::-1]), self.bits
        )

    def blocked(self, w: int, remaining: int) -> int:
        pending = remaining & self.uses[w]
        return self.cones[(pending & -pending).bit_length() - 1] if pending else 0


def _dependencies(ir: CircuitIR, bits: int) -> _Dependencies:
    """Share the dependency DAG and one traversal of all initial rank sets."""
    n = ir.n_wires
    count = len(ir.instructions)
    uses = [0] * n
    cones = [0] * count
    for i in reversed(range(count)):
        cone = 1 << i
        for w in ir.instructions[i].wires:
            later = uses[w]
            if later:
                cone |= cones[(later & -later).bit_length() - 1]
            uses[w] |= 1 << i
        cones[i] = cone

    roots = [cones[(use & -use).bit_length() - 1] if use else 0 for use in uses]
    # Qubits outside the union of touched suffixes are already finished.
    touched = [
        sum(1 << w for w, use in enumerate(uses) if use & root) for root in roots
    ]
    active = [int(bool(root)) for root in roots]
    serial: list[tuple[int, int, int, tuple[int, ...], int]] = []
    grouped: list[tuple[int, int, tuple[int, ...], int]] = []
    for ranks in combinations(range(n), bits):
        mask = live = required = 0
        for w in ranks:
            mask |= roots[w]
            live |= touched[w]
            required += active[w]
        # Each used rank qubit contributes its own first gate to mask.
        # Only construct parent-linked states for the winning rank sets.
        pending = mask.bit_count()
        key = (required, pending, -(mask & -mask).bit_length(), ranks, mask)
        if len(serial) < _WIDTH or key < serial[-1]:
            insort(serial, key)
            if len(serial) > _WIDTH:
                serial.pop()
        joint = (max(0, bits + live.bit_count() - n), pending, ranks, mask)
        if len(grouped) < _WIDTH or joint < grouped[-1]:
            insort(grouped, joint)
            if len(grouped) > _WIDTH:
                grouped.pop()
    return _Dependencies(
        uses,
        cones,
        [_State(r, m) for _, _, _, r, m in serial],
        [_State(r, m) for _, _, r, m in grouped],
        ir,
        bits,
    )


def _advance(
    state: _State, incoming: tuple[int, ...], outgoing: tuple[int, ...], remaining: int
) -> _State:
    """Expand only selected boundaries. Intermediate swaps execute no gates."""
    for i, (a, b) in enumerate(zip(incoming, outgoing, strict=True)):
        ranks = tuple(sorted(b if w == a else w for w in state.ranks))
        state = _State(
            ranks, remaining if i + 1 == len(incoming) else state.remaining, state
        )
    return state


def _search(
    ir: CircuitIR, graph: _Dependencies, *, reuse: bool = False, swap_budget: int = 0
) -> _State | None:
    """Expand one swap or one joint boundary per round."""
    n = ir.n_wires
    uses = graph.uses
    blocked = graph.blocked

    width = _WIDTH
    if swap_budget:
        beam = graph.grouped
        # Each round must release at least one rank qubit. Bound the
        # depth by the incumbent route as well as the planning budget.
        for _ in range(min(8, swap_budget)):
            choices = {}
            for state in beam:
                if not state.remaining:
                    return state
                heads = [blocked(w, state.remaining) for w in range(n)]
                incoming = tuple(w for w in state.ranks if heads[w])
                spent = 0
                ancestor = state.parent
                while ancestor is not None:
                    spent += 1
                    ancestor = ancestor.parent
                # Every new rank qubit with pending gates will need to
                # come back at least once before the program ends.
                available = [w for w in range(n) if w not in state.ranks]
                # Prefer finished qubits that just arrived in the leading
                # local slots. Evicting them keeps the next send contiguous.
                previous = state.parent
                if previous is not None:
                    while (
                        previous.parent
                        and previous.parent.remaining == previous.remaining
                    ):
                        previous = previous.parent
                    available.sort(key=lambda w: w not in previous.ranks)
                done = [w for w in available if not heads[w]][: len(incoming)]
                need = len(incoming) - len(done)
                if spent + len(incoming) + need > swap_budget:
                    continue
                pool = nsmallest(
                    width,
                    (w for w in available if heads[w]),
                    key=lambda w: heads[w].bit_count(),
                )
                origin = state
                while origin.parent:
                    origin = origin.parent
                for extra in combinations(pool, need):
                    remaining = 0
                    for w in extra:
                        remaining |= heads[w]
                    if remaining == state.remaining:
                        continue
                    outgoing = (*done, *extra)
                    if not remaining:
                        return _advance(state, incoming, outgoing, remaining)
                    ranks = tuple(
                        sorted((*[w for w in state.ranks if not heads[w]], *outgoing))
                    )
                    key = (remaining, ranks)
                    if key in choices:
                        continue
                    # All still-active evictions must return. Rank against the
                    # original slots before constructing parent chains.
                    packed = sum(bool(uses[w] & remaining) for w in origin.ranks)
                    priority = (
                        need,
                        packed,
                        remaining.bit_count(),
                        -(remaining & -remaining).bit_length(),
                        ranks,
                    )
                    choices[key] = (priority, state, incoming, outgoing, remaining)
            beam = [
                _advance(state, incoming, outgoing, mask)
                for _, state, incoming, outgoing, mask in nsmallest(
                    width, choices.values(), key=lambda item: item[0]
                )
            ]
        return None
    beam = graph.serial
    for _ in range(64):
        if not beam or not beam[0].remaining:
            return beam[0] if beam else None
        single_choices = {}
        for state in beam:
            todo = state.remaining
            heads = [blocked(w, todo) for w in range(n)]
            # Each minimal blocked gate can be released by bringing its
            # missing operands back. A two-rank-bit CX may need two swaps
            # before a single gate becomes ready.
            for single_incoming in state.ranks:
                cone = heads[single_incoming]
                if not cone:
                    continue
                root = (cone & -cone).bit_length() - 1
                gate = ir.instructions[root]
                others = 0
                for w in state.ranks:
                    if w != single_incoming:
                        others |= heads[w]
                if others & (1 << root) and not all(
                    w in state.ranks for w in gate.wires
                ):
                    continue
                kept = tuple(w for w in state.ranks if w != single_incoming)
                active = sum(bool(heads[w]) for w in kept)
                for single_outgoing in range(n):
                    if single_outgoing in state.ranks or single_outgoing in gate.wires:
                        continue
                    remaining = others | heads[single_outgoing]
                    ranks = tuple(sorted((*kept, single_outgoing)))
                    key = (remaining, ranks)
                    if key in single_choices:
                        continue
                    # Every kept head is already included in the union.
                    # Only the single_outgoing qubit changes the active count.
                    repeat = (
                        reuse
                        and state.parent is not None
                        and single_outgoing in state.parent.ranks
                    )
                    single_priority = (
                        active + bool(heads[single_outgoing]),
                        not repeat,
                        remaining.bit_count(),
                        -(remaining & -remaining).bit_length(),
                        ranks,
                    )
                    single_choices[key] = (single_priority, remaining, state)
        beam = [
            _State(score[-1], mask, parent)
            for score, mask, parent in nsmallest(
                width, single_choices.values(), key=lambda item: item[0]
            )
        ]
    return None


def _rotate_controls(
    ir: CircuitIR, bits: int, limit: int
) -> tuple[CircuitIR, list[_State]] | None:
    """Cycle several rank bits through the same contiguous local position."""
    from .residency import commuting_runs

    runs = commuting_runs(ir)
    if runs is None:
        return None
    layers, common = runs
    if len(common) <= bits or len(layers) * bits > limit:
        return None
    pool = sorted(common, reverse=True)
    ranks = pool[:bits]
    joint = (
        len(pool) >= 2 * bits
        and ir.n_wires - bits >= 25
        and joint_cost(
            ShardCost(ir.n_wires - bits), bits, tuple(range(bits)), direct=True
        )
        is not None
    )
    spares = pool[bits : 2 * bits] if joint else [pool[bits]]
    gates: list[Instruction] = []
    full = (1 << len(ir.instructions)) - 1
    path = []
    for rotations, fan in layers:
        for group in (rotations, fan):
            gates.extend(g for g in group if g.wires[0] not in ranks)
        incoming = tuple(ranks)
        for slot, wire in enumerate(incoming):
            mask = full ^ ((1 << len(gates)) - 1)
            path.append(_State(tuple(ranks), mask))
            j = slot if joint else 0
            ranks[slot], spares[j] = spares[j], wire
            if not joint:
                for group in (rotations, fan):
                    gates.extend(g for g in group if g.wires[0] == wire)
        if joint:
            # Each deferred rotation commutes with every other control's
            # CX. The entire group can arrive before its first consumer.
            for group in (rotations, fan):
                gates.extend(g for g in group if g.wires[0] in incoming)
    path.append(_State(tuple(ranks), 0))
    return replace(ir, instructions=tuple(gates)), path


def _combine(uses: list[int], path: list[_State]) -> None:
    """Defer independent gates to keep a longer contiguous local interval."""
    for i in range(1, len(path) - 1):
        before, stage, after = path[i - 1 : i + 2]
        interval = before.remaining ^ stage.remaining
        if interval and not any(uses[w] & interval for w in after.ranks):
            path[i] = _State(stage.ranks, before.remaining)


def _traffic(
    plan: PersistentStatevectorLayoutPlan, model: ShardCost
) -> tuple[int, float]:
    """Outbound bytes and exchange time using the runtime boundary policy."""
    from ..communication.topology import joint_boundary

    sent = 0
    cost = 0.0
    for _, group in groupby(plan.swaps, key=lambda swap: swap.before_instruction):
        boundary = tuple(group)
        size = len(boundary)
        joint = joint_boundary(model, plan.rank_bits, boundary) if size > 1 else None
        if joint is None:
            sent += size * (model.shard_bytes // 2)
            cost += model.exchange(size)
        else:
            sent += model.shard_bytes - (model.shard_bytes >> size)
            cost += joint
    return sent, cost


_placements = thread_local()


def _slot_policy(bits: int) -> tuple[bool, bool]:
    """Use the same rank-count policy for cache lookup and placement."""
    auto = os.getenv("FQ_STATEVECTOR_JOINT_SLOTS", "").strip().lower() == "auto"
    return (
        auto or get_bool("FQ_STATEVECTOR_JOINT_SLOTS", False),
        get_bool("FQ_STATEVECTOR_WIDE_SECTORS", auto and bits == 3),
    )


def _placement_key(ir: CircuitIR, bits: int) -> tuple[object, ...] | None:
    """Cache only dependency schedules. Never retain parameters or states."""
    from ..communication.topology import joint_mode
    from .cuts import _enabled, choose, reduce_traffic, retime

    if (
        "FQ_STATEVECTOR_RANK_COSTS" in os.environ
        or not get_bool("FQ_STATEVECTOR_SHARD_COST", True)
        or not _enabled(ShardCost(ir.n_wires - bits), len(ir.instructions))
    ):
        return None
    return (
        ir.n_wires,
        bits,
        choose,
        retime,
        reduce_traffic,
        _slot_policy(bits),
        joint_mode(),
        get_bool("FQ_STATEVECTOR_JOINT_PIPELINE", True),
        tuple((g.name, tuple(g.wires)) for g in ir.instructions),
    )


def multi_layout(
    ir: CircuitIR, world_size: int, *, merge: bool
) -> tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan | None]:
    """Retain a fixed-order candidate as an upper bound on half-shard traffic."""
    bits = world_size.bit_length() - 1
    n = ir.n_wires
    identity = tuple(range(n))
    if (
        world_size not in (4, 8)
        or n <= bits + 1
        or ir.measurements
        or ir.observables
        or not 1 <= len(ir.instructions) <= 4096
        or any(
            not is_matrix_gate(g, capacity=n - bits)
            or any(type(value) not in (int, float) for value in g.params.values())
            for g in ir.instructions
        )
    ):
        return ir, identity, None
    local = n - bits
    # A diagonal operation or rank control with a local target already
    # runs without traffic in canonical order.
    if all(
        _is_diagonal_instruction(g)
        or (g.wires[-1] < local if g.name == "cx" else max(g.wires) < local)
        for g in ir.instructions
    ):
        return ir, identity, None
    key = _placement_key(ir, bits) if merge else None
    if key is not None:
        if not hasattr(_placements, "cache"):
            _placements.cache = OrderedDict()
        cache = _placements.cache
        if key in cache:
            cache.move_to_end(key)
            cached, geometry = cache[key]
            if cached is None:
                return ir, identity, geometry[1]
            return _emit(ir, cached, geometry)

    def remember(route: list[_State] | None, geometry: Geometry) -> None:
        if key is not None:
            cache[key] = (route, geometry)
            if len(cache) > 32:
                cache.popitem(last=False)

    original = plan_persistent_statevector_layout(ir, world_size=world_size)
    if not merge:
        return ir, identity, original
    graph = _dependencies(ir, bits)
    best = _search(ir, graph)
    if best is None:
        remember(None, (identity, original))
        return ir, identity, original
    path = _path(best)
    rotated = _rotate_controls(ir, bits, min(len(path) - 1, len(original.swaps)))
    # Wider gates can participate in dependency search, but the tile cost
    # model and link profiles only score one- and two-qubit factors.
    pairwise = all(len(g.wires) <= 2 for g in ir.instructions)
    enabled = "FQ_STATEVECTOR_RANK_COSTS" in os.environ and get_bool(
        "FQ_STATEVECTOR_SHARD_COST", True
    )
    if not enabled or not pairwise:
        if rotated is not None:
            return _materialize(*rotated, bits)
        if len(path) - 1 >= len(original.swaps):
            remember(None, (identity, original))
            return ir, identity, original
        _combine(graph.uses, path)
        prior = _geometry(ir, path, bits)
        model = ShardCost(local)
        if (
            not pairwise
            or "FQ_STATEVECTOR_RANK_COSTS" in os.environ
            or not get_bool("FQ_STATEVECTOR_SHARD_COST", True)
            or joint_cost(model, bits, tuple(range(bits)), direct=True) is None
            or len(path) - 1 < bits
            or (len(path) - 1 == bits and path[0].remaining == path[bits - 1].remaining)
        ):
            remember(path, prior)
            return _emit(ir, path, prior)
        route = _path(_search(ir, graph, swap_budget=len(path) - 1))
        if route and len(route) <= len(path):
            candidate = _geometry(ir, route, bits)
            old_bytes, old_cost = _traffic(prior[1], model)
            new_bytes, new_cost = _traffic(candidate[1], model)
            if new_bytes < old_bytes and new_cost + model.launch < old_cost:
                path, prior = route, candidate
        from .cuts import choose, reduce_traffic, retime

        path, prior = choose(ir, graph, path, prior, model)
        path, prior = retime(ir, path, prior, model)
        path, prior = reduce_traffic(ir, graph, path, prior, model, len(original.swaps))
        joint, wide = _slot_policy(bits)
        if key is not None and joint:
            from .residency import joint_slots

            placed = joint_slots(*prior)
            if placed[1] is not prior[1]:
                sent, cost = _traffic(prior[1], model)
                payload, estimate = _traffic(placed[1], model)
                if payload <= sent and estimate < cost:
                    from .cuts import _local_cost

                    replay = replace(model, local_replay=True)
                    if estimate + _local_cost(ir, path, placed, replay) < (
                        cost + _local_cost(ir, path, prior, replay)
                    ):
                        prior = placed
        if key is not None and wide:
            from .residency import widen_runs

            wider = widen_runs(*prior)
            if wider[1] is not prior[1]:
                from .cuts import _local_cost

                replay = replace(model, local_replay=True)
                if _local_cost(ir, path, wider, replay) <= _local_cost(
                    ir, path, prior, replay
                ):
                    prior = wider
        remember(path, prior)
        return _emit(ir, path, prior)

    from ..communication.topology import link_times, place

    model = ShardCost(local)
    links = link_times(model, bits)
    if rotated is not None:
        # Preserve the specialized fused receive + CX schedule.
        return place(_materialize(*rotated, bits), model, links)[1]

    # Keep the original dependency beam unless a new cut saves at least
    # one local streaming pass. Pack savings alone can be within model error.
    baseline_candidate = (ir, identity, original)
    if len(path) - 1 < len(original.swaps):
        combined = path.copy()
        _combine(graph.uses, combined)
        baseline_candidate = _materialize(ir, combined, bits)
    baseline, baseline_placement = place(baseline_candidate, model, links)
    candidates = [(ir, identity, original)]
    alternate = _search(ir, graph, reuse=True) if len(path) > 2 else None
    for route in (path, _path(alternate)):
        if not route or len(route) - 1 > len(original.swaps):
            continue
        candidates.append(_materialize(ir, route, bits))
        before = tuple(stage.remaining for stage in route)
        _combine(graph.uses, route)
        if tuple(stage.remaining for stage in route) != before:
            candidates.append(_materialize(ir, route, bits))
    score, chosen = min(
        (place(c, model, links) for c in candidates), key=lambda x: x[0]
    )
    margin = model.launch + 2 * model.shard_bytes / model.memory
    return chosen if score + margin < baseline else baseline_placement


def _path(best: _State | None) -> list[_State]:
    path = []
    while best is not None:
        path.append(best)
        best = best.parent
    path.reverse()
    return path


def _materialize(ir: CircuitIR, path: list[_State], bits: int) -> Candidate:
    return _emit(ir, path, _geometry(ir, path, bits))


def _geometry(
    ir: CircuitIR, path: list[_State], bits: int
) -> tuple[tuple[int, ...], PersistentStatevectorLayoutPlan]:
    """Price a candidate using only its masks, swaps and physical slots."""
    n = ir.n_wires
    identity = tuple(range(n))
    ranks = path[0].ranks
    front: tuple[int, ...] = ()
    if (
        len(path) > bits
        and path[0].remaining == path[bits - 1].remaining
        and not set(ranks).intersection(path[bits].ranks)
        and joint_cost(
            ShardCost(ir.n_wires - bits), bits, tuple(range(bits)), direct=True
        )
        is not None
    ):
        # Make the first joint boundary contiguous. Repeated alternating
        # groups reuse these same physical positions on every layer.
        front = path[bits].ranks
    logical = (
        list(front)
        + [w for w in identity if w not in ranks and w not in front]
        + list(ranks)
    )
    order = tuple(logical.index(w) for w in identity)
    mapping = list(identity)
    swaps = []
    segments = []
    start = 0
    initial = set(ranks)
    for stage in path:
        if stage.ranks != ranks:
            a = order[next(w for w in stage.ranks if w not in ranks)]
            b = order[next(w for w in ranks if w not in stage.ranks)]
            swaps.append(StatevectorLayoutSwap(start, a, b, mapping[a], mapping[b]))
            mapping[a], mapping[b] = mapping[b], mapping[a]
            ranks = stage.ranks
        stop = len(ir.instructions) - stage.remaining.bit_count()
        if stop > start:
            segments.append(StatevectorLayoutSegment(start, stop, tuple(mapping)))
        start = stop
    plan = PersistentStatevectorLayoutPlan(
        n,
        bits,
        identity,
        tuple(mapping),
        tuple(swaps),
        tuple(segments),
        sum(not initial.isdisjoint(g.wires) for g in ir.instructions),
    )
    if swaps:
        from .residency import place_slots

        _, order, plan = place_slots(order, plan)
    return order, plan


def _emit(
    ir: CircuitIR,
    path: list[_State],
    geometry: Geometry,
) -> Candidate:
    """Remap each instruction once, using the final composed permutation."""
    order, plan = geometry
    gates: list[Instruction] = []
    pending = (1 << len(ir.instructions)) - 1
    for stage in path:
        ready = pending ^ stage.remaining
        while ready:
            bit = ready & -ready
            gates.append(
                remap_instruction_qubits(ir.instructions[bit.bit_length() - 1], order)
            )
            ready ^= bit
        pending = stage.remaining
    scheduled = replace(
        ir,
        instructions=tuple(gates),
        metadata={
            **ir.metadata,
            "statevector_dependency_scheduled": True,
            "statevector_logical_to_physical_wires": order,
        },
    )
    return scheduled, order, plan
