"""Bounded dependency search for two to four rank-address bits."""

from __future__ import annotations

import os
from bisect import insort
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import cached_property
from heapq import nsmallest
from itertools import combinations, groupby
from threading import local as thread_local
from typing import TYPE_CHECKING, NamedTuple

import torch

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
from .policy import is_controlled_pair, is_matrix_gate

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
_MAX_HOST_STEPS = 24


@dataclass(frozen=True)
class _Dependencies:
    uses: list[int]
    blocking_uses: list[int]
    cross_node: bool
    cones: list[int]
    serial: list[_State]
    grouped: list[_State]
    ir: CircuitIR
    bits: int

    @cached_property
    def backward(self) -> _Dependencies:
        """Share reverse cones only for the lifetime of this placement search."""
        return _dependencies(
            replace(self.ir, instructions=self.ir.instructions[::-1]),
            self.bits,
            cross_node=self.cross_node,
        )

    @cached_property
    def commuting(self) -> _Dependencies | None:
        """Share relaxed cones between the host search and tighter retries."""
        # Within a run of diagonal operands and controls on a qubit, only
        # other qubits impose order. A target must still precede the entire
        # run and the next target, so its cone includes every later use.
        n = self.ir.n_wires
        suffix = [0] * n
        target = [0] * n
        cones = [0] * len(self.cones)
        for i in reversed(range(len(self.cones))):
            bit = 1 << i
            qubits = self.ir.instructions[i].wires
            cone = bit
            for w in qubits:
                cone |= suffix[w] if self.blocking_uses[w] & bit else target[w]
            for w in qubits:
                suffix[w] |= cone
                if self.blocking_uses[w] & bit:
                    target[w] = cone
            cones[i] = cone
        return replace(self, cones=cones) if cones != self.cones else None

    @cached_property
    def last_blockers(self) -> int:
        """A cone reaches every active qubit iff it contains all final targets."""
        return _last_blockers(self.blocking_uses)

    def blocked(self, w: int, remaining: int) -> int:
        pending = remaining & self.blocking_uses[w]
        return self.cones[(pending & -pending).bit_length() - 1] if pending else 0

    @cached_property
    def crossing_masks(self) -> tuple[int, ...]:
        """Mark the last blocker per qubit that defeats each relaxed budget."""
        last = self.last_blockers
        if not last:
            return ()
        masks = [last]
        pending = self.blocking_uses.copy()
        # A suffix cannot finish in one step if it blocks every qubit.
        # For another step, a blocker still fails if its cone contains
        # every marker of the previous budget. Blockers on one qubit have
        # nested cones, so scan backwards and never revisit a success.
        for _ in range(1, _MAX_HOST_STEPS):
            mask = 0
            for wire, uses in enumerate(pending):
                while uses:
                    index = uses.bit_length() - 1
                    if self.cones[index] & masks[-1] == masks[-1]:
                        mask |= 1 << index
                        break
                    uses ^= 1 << index
                if not uses:
                    # This qubit can now finish every suffix.
                    return tuple(masks)
                pending[wire] = uses
            masks.append(mask)
        return tuple(masks)


def _dependencies(
    ir: CircuitIR, bits: int, *, cross_node: bool = False
) -> _Dependencies:
    """Share the dependency DAG and one traversal of all initial rank sets."""
    n = ir.n_wires
    count = len(ir.instructions)
    uses = [0] * n
    blocking_uses = [0] * n if cross_node else uses
    cones = [0] * count
    for i in reversed(range(count)):
        instruction = ir.instructions[i]
        cone = 1 << i
        for w in instruction.wires:
            later = uses[w]
            if later:
                cone |= cones[(later & -later).bit_length() - 1]
            uses[w] |= 1 << i
        # Diagonal gates and a sharded control with a local target can run
        # without moving the rank bit. Keep their dependency edges above,
        # but do not let those operands block a layout interval.
        if cross_node and not _is_diagonal_instruction(instruction):
            for position, w in enumerate(instruction.wires):
                if position == 0 and is_controlled_pair(instruction):
                    continue
                blocking_uses[w] |= 1 << i
        cones[i] = cone

    if not cross_node:
        blocking_uses = list(uses)
    roots = [
        cones[(use & -use).bit_length() - 1] if use else 0 for use in blocking_uses
    ]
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
        blocking_uses,
        cross_node,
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


def _host_candidates(
    graph: _Dependencies, budget: int, crossings: int
) -> Iterator[list[_State]]:
    """Keep successful strict routes before relaxing control dependencies."""
    if graph.bits == 3 or crossings >= 3:
        yield from _host_routes(graph, budget, crossings=crossings)
    if crossings >= 4:
        yield from _host_routes(graph, budget, crossings=crossings, lookahead=True)
    relaxed = graph.commuting
    if relaxed is not None:
        yield from _host_routes(relaxed, budget, crossings=crossings, lookahead=True)


def _last_blockers(blocking_uses: list[int]) -> int:
    """Mark the last blocking gate per qubit, or return zero for an idle qubit."""
    # A cone containing any blocker on a qubit includes its last blocker,
    # even when controls commute. One gate may block multiple qubits.
    mask = 0
    for pending in blocking_uses:
        if not pending:
            return 0
        mask |= 1 << (pending.bit_length() - 1)
    return mask


def _host_routes(
    graph: _Dependencies,
    budget: int,
    *,
    crossings: int,
    lookahead: bool = False,
) -> Iterator[list[_State]]:
    """Reserve one rank slot for a long interval between host transfers."""
    allow_replacement = crossings >= 3
    n = graph.ir.n_wires
    full = (1 << len(graph.ir.instructions)) - 1
    roots = [graph.blocked(w, full) for w in range(n)]
    seeds: list[tuple[bool, int, int, int, tuple[int, ...], int]] = []
    last = graph.last_blockers
    for target, uses in enumerate(graph.blocking_uses):
        # A projected prefix can leave target on the host bit until its
        # next blocking gate. Find the earliest such gate whose dependency
        # cone leaves at least one finished qubit to replace target.
        forbidden = 0
        while last and uses:
            bit = uses & -uses
            cone = graph.cones[bit.bit_length() - 1]
            if cone & last != last:
                break
            forbidden |= bit
            uses ^= bit
        pool = nsmallest(
            graph.bits,
            (w for w in range(n) if w != target and not roots[w] & forbidden),
            key=lambda w: roots[w].bit_count(),
        )
        replace_early = len(pool) < graph.bits
        if replace_early:
            if not allow_replacement:
                continue
            # Prefer a finished replacement. If none is reachable, try to
            # leave few blocking gates on the host qubit after projection.
            pending = graph.blocking_uses[target]
            pool = nsmallest(
                graph.bits,
                (w for w in range(n) if w != target),
                key=lambda w: ((roots[w] & pending).bit_count(), roots[w].bit_count()),
            )
        mask = 0
        for w in pool:
            mask |= roots[w]
        tail = graph.blocked(target, mask)
        seeds.append(
            (
                replace_early,
                tail.bit_count(),
                mask.bit_count(),
                target,
                tuple(sorted(pool)),
                mask,
            )
        )
    # A short first suffix can force an early second host swap. On long
    # routes try a bounded set of alternate anchors from the same prefix scan.
    if lookahead:
        # Screen all projected host qubits together before spending any
        # of the eight route slots on an unreachable crossing budget.
        tails = {seed: graph.blocked(seed[3], seed[-1]) for seed in seeds}
        if not _can_reduce_crossings(graph, set(tails.values()), crossings - 1):
            return
        choices = []
        for seed in sorted(seeds):
            if _can_reduce_crossings(graph, {tails[seed]}, crossings - 1):
                choices.append(seed)
                if len(choices) == 8:
                    break
    else:
        choices = nsmallest(8 if allow_replacement else 1, seeds)
        if allow_replacement and not _can_reduce_crossings(
            graph, {seed[-1] for seed in choices}, crossings
        ):
            return
    deferred: list[list[_State]] = []
    for _, _, _, anchor, ranks, mask in choices:
        path = _extend_host_route(
            graph,
            budget,
            _State(ranks, mask),
            anchor,
            allow_replacement,
            transfers_left=crossings - 1 if lookahead else None,
        )
        if path is None and lookahead and allow_replacement:
            # A local tie can consume the only viable next host qubit.
            # Retry once, preserving long free prefixes for host swaps.
            path = _extend_host_route(
                graph,
                budget,
                _State(ranks, mask),
                anchor,
                allow_replacement,
                transfers_left=crossings - 1,
                reserve_host=True,
            )
        if path:
            # Preserve the original preference among shorter routes.
            if (
                len(path) <= 8 * graph.bits + 1
                and len({s.remaining for s in path}) <= 9
            ):
                yield path
            elif crossings >= 4:
                deferred.append(path)
    yield from deferred


def _can_reduce_crossings(graph: _Dependencies, frontier: set[int], steps: int) -> bool:
    # Relax local rank constraints, allowing any host qubit at each step.
    # Every suffix here is a union of cones. A missing marker means the
    # corresponding qubit has passed all blockers that exceed this budget.
    if steps == 0:
        return 0 in frontier
    if steps < 0 or not frontier:
        return False
    steps = min(steps, _MAX_HOST_STEPS)
    masks = graph.crossing_masks
    if steps > len(masks):
        return True
    required = masks[steps - 1]
    return any(tail & required != required for tail in frontier)


def _extend_host_route(
    graph: _Dependencies,
    budget: int,
    state: _State,
    anchor: int,
    allow_replacement: bool,
    *,
    transfers_left: int | None = None,
    reserve_host: bool = False,
) -> list[_State] | None:
    n = graph.ir.n_wires
    for step in range(min(budget, _MAX_HOST_STEPS)):
        todo = state.remaining
        heads = [graph.blocked(w, todo) for w in range(n)]
        available = [w for w in range(n) if w not in state.ranks]
        done = [w for w in available if not heads[w]]
        # Pair the outgoing host qubit with the incoming one. Until a
        # replacement is ready, only the other rank slots may move.
        first: tuple[int, ...] = ()
        if step == 0:
            first = (anchor,)
        elif heads[anchor] and done:
            first = (done[0],)
        elif allow_replacement and heads[anchor] == todo:
            # Every pending gate depends on bringing this qubit back.
            # On long routes, skip short suffixes that would still
            # require too many host transfers even with free local swaps.
            if transfers_left is not None:
                options = sorted(available, key=lambda w: heads[w].bit_count())
                choice = next(
                    (
                        w
                        for w in options
                        if _can_reduce_crossings(graph, {heads[w]}, transfers_left - 1)
                    ),
                    None,
                )
                if choice is None:
                    return None
                first = (choice,)
                transfers_left -= 1
            else:
                first = (min(available, key=lambda w: heads[w].bit_count()),)
        incoming = tuple(w for w in state.ranks if heads[w] and w != anchor)
        if step and first:
            incoming = (anchor, *incoming)
        budget -= len(incoming)
        if not incoming or budget < 0:
            return None
        outgoing = (
            first
            + tuple(w for w in done if w not in first)[: len(incoming) - len(first)]
        )
        base = 0
        for w in (*state.ranks, *outgoing):
            if w not in incoming:
                base |= heads[w]
        candidates = [w for w in available if heads[w] and w not in outgoing]
        if reserve_host:
            candidates.sort(key=lambda w: heads[w].bit_count(), reverse=True)
        best: tuple[int, int, tuple[int, ...]] | None = None
        for extra in combinations(candidates, len(incoming) - len(outgoing)):
            remaining = base
            for w in extra:
                remaining |= heads[w]
            key = (remaining.bit_count(), remaining, extra)
            # Keep the first combination on a tie. The default candidate
            # order is lexicographic, as in the original route search.
            if best is None or key[:2] < best[:2]:
                best = key
        if best is None or best[1] == todo:
            return None
        state = _advance(state, incoming, outgoing + best[2], best[1])
        if not state.remaining:
            return _path(state)
        if first:
            anchor = first[0]
    return None


def _grouped_search(
    graph: _Dependencies, swap_budget: int
) -> tuple[_State | None, int | None]:
    """Return the route and the first larger budget that could change the beam."""
    n = graph.ir.n_wires
    uses = graph.uses
    blocked = graph.blocked
    width = _WIDTH
    next_budget = None
    beam = graph.grouped
    # Each round must release at least one rank qubit. Bound the
    # depth by the incumbent route as well as the planning budget.
    for _ in range(min(8, swap_budget)):
        choices = {}
        for state in beam:
            if not state.remaining:
                return state, next_budget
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
                    previous.parent and previous.parent.remaining == previous.remaining
                ):
                    previous = previous.parent
                available.sort(key=lambda w: w not in previous.ranks)
            done = [w for w in available if not heads[w]][: len(incoming)]
            need = len(incoming) - len(done)
            required = spent + len(incoming) + need
            if required > swap_budget:
                if next_budget is None or required < next_budget:
                    next_budget = required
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
                    return _advance(state, incoming, outgoing, remaining), next_budget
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
    return None, next_budget


def _search(
    ir: CircuitIR, graph: _Dependencies, *, reuse: bool = False, swap_budget: int = 0
) -> _State | None:
    """Expand one swap or one joint boundary per round."""
    n = ir.n_wires
    blocked = graph.blocked

    width = _WIDTH
    if swap_budget:
        return _grouped_search(graph, swap_budget)[0]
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
    ir: CircuitIR, bits: int, limit: int, model: ShardCost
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
        and joint_cost(model, bits, tuple(range(bits)), direct=True) is not None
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
    measured = _transport(plan, model)
    return measured.sent_bytes, measured.cost


class _Transport(NamedTuple):
    inter_node_bytes: int
    cross_boundaries: int
    cross_messages: int
    sent_bytes: int
    cost: float

    @property
    def key(self) -> tuple[int, float, int, int, int]:
        return (
            self.inter_node_bytes,
            self.cost,
            self.cross_boundaries,
            self.sent_bytes,
            self.cross_messages,
        )


def _transport(plan: PersistentStatevectorLayoutPlan, model: ShardCost) -> _Transport:
    """Return the complete exchange key used by multi-node placement."""
    from ..communication.topology import boundary_transport, link_times

    inter_node_bytes = 0
    cross_boundaries = 0
    cross_messages = 0
    sent = 0
    cost = 0.0
    links = link_times(model, plan.rank_bits)
    for _, group in groupby(plan.swaps, key=lambda swap: swap.before_instruction):
        measured = boundary_transport(model, plan.rank_bits, tuple(group), links=links)
        inter_node_bytes += measured.inter_node_bytes
        if measured.inter_node_bytes:
            cross_boundaries += 1
            cross_messages += measured.messages
        sent += measured.sent_bytes
        cost += measured.cost
    return _Transport(
        inter_node_bytes,
        cross_boundaries,
        cross_messages,
        sent,
        cost,
    )


_placements = thread_local()


def _slot_policy(bits: int) -> tuple[bool, bool]:
    """Use the same rank-count policy for cache lookup and placement."""
    auto = os.getenv("FQ_STATEVECTOR_JOINT_SLOTS", "").strip().lower() == "auto"
    return (
        auto or get_bool("FQ_STATEVECTOR_JOINT_SLOTS", False),
        get_bool("FQ_STATEVECTOR_WIDE_SECTORS", auto and bits == 3),
    )


def _placement_key(
    ir: CircuitIR, bits: int, *, local_world_size: int | None = None
) -> tuple[object, ...] | None:
    """Cache only dependency schedules. Never retain parameters or states."""
    from ..communication.hierarchical import (
        configured_dynamic_int8,
        configured_dynamic_int8_block_size,
    )
    from ..communication.topology import joint_mode, joint_pipeline, projection_enabled
    from ..execution.prefix import projection_gate
    from .cuts import _enabled, choose, reduce_traffic, retime

    model = ShardCost.for_topology(
        ir.n_wires - bits,
        world_size=1 << bits,
        local_world_size=local_world_size,
        state_dtype=getattr(torch, ir.dtype),
    )
    if (
        "FQ_STATEVECTOR_RANK_COSTS" in os.environ
        or not get_bool("FQ_STATEVECTOR_SHARD_COST", True)
        or not _enabled(model, len(ir.instructions))
    ):
        return None
    return (
        ir.n_wires,
        bits,
        model.state_dtype,
        local_world_size if local_world_size is not None else 1 << bits,
        model.cross_node_rank_bits,
        model.cross_node_scale,
        choose,
        retime,
        reduce_traffic,
        _slot_policy(bits),
        joint_mode(),
        joint_pipeline(
            two_by_two=bits == 2 and model.cross_node_rank_bits == frozenset({1}),
            dtype=model.state_dtype,
        ),
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", True),
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_PIPELINE", True),
        get_bool("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", False),
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", True),
        os.getenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", "complex64")
        .strip()
        .lower(),
        os.getenv(
            "FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE",
            (
                "1.0"
                if os.getenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", "complex64")
                .strip()
                .lower()
                == "complex64"
                else "1024.0"
            ),
        ).strip(),
        configured_dynamic_int8(),
        str(configured_dynamic_int8_block_size()),
        os.getenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", "int8").strip().lower(),
        # Placement can reorder and remap any gate into the prefix. Keep
        # eligibility, never parameter values, in the schedule cache.
        (
            tuple(projection_gate(g, ir.n_wires) for g in ir.instructions)
            if projection_enabled(model, bits)
            else None
        ),
        tuple((g.name, tuple(g.wires)) for g in ir.instructions),
    )


def multi_layout(
    ir: CircuitIR,
    world_size: int,
    *,
    merge: bool,
    local_world_size: int | None = None,
) -> tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan | None]:
    """Retain a fixed-order candidate as an upper bound on half-shard traffic."""
    bits = world_size.bit_length() - 1
    n = ir.n_wires
    identity = tuple(range(n))
    if (
        world_size not in (4, 8, 16)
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
        or (g.wires[-1] < local if is_controlled_pair(g) else max(g.wires) < local)
        for g in ir.instructions
    ):
        return ir, identity, None
    model = ShardCost.for_topology(
        local,
        world_size=world_size,
        local_world_size=local_world_size,
        state_dtype=getattr(torch, ir.dtype),
    )
    topology_enabled = get_bool("FQ_STATEVECTOR_SHARD_COST", True) and (
        "FQ_STATEVECTOR_RANK_COSTS" in os.environ or bool(model.cross_node_rank_bits)
    )
    if topology_enabled:
        from ..communication.topology import (
            link_times,
            place,
            projection_enabled,
            rank_placement,
        )

        links = link_times(model, bits)

        def finish(candidate: Candidate) -> Candidate:
            return place(candidate, model, links)[1]

    else:
        links = None

        def finish(candidate: Candidate) -> Candidate:
            return candidate

    key = _placement_key(ir, bits, local_world_size=local_world_size) if merge else None
    if key is not None:
        if not hasattr(_placements, "cache"):
            _placements.cache = OrderedDict()
        cache = _placements.cache
        if key in cache:
            cache.move_to_end(key)
            cached, geometry, rotation = cache[key]
            if rotation is not None:
                rotated = _rotate_controls(ir, bits, rotation, model)
                if rotated is not None:
                    return finish(_emit(rotated[0], cached, geometry))
            elif cached is None:
                return finish((ir, identity, geometry[1]))
            else:
                # Ordinary schedules store the final rank slots. The key
                # covers projection eligibility and transport settings.
                return _emit(ir, cached, geometry)
            # A policy change can make a stored rotation inapplicable.
            cache.pop(key, None)

    def remember(
        route: list[_State] | None,
        geometry: Geometry,
        *,
        rotation: int | None = None,
    ) -> None:
        if key is not None:
            cache[key] = (route, geometry, rotation)
            if len(cache) > 32:
                cache.popitem(last=False)

    original = plan_persistent_statevector_layout(ir, world_size=world_size)
    if not merge:
        return ir, identity, original
    graph = _dependencies(ir, bits, cross_node=bool(model.cross_node_rank_bits))
    best = _search(ir, graph)
    if best is None:
        remember(None, (identity, original))
        return finish((ir, identity, original))
    path = _path(best)
    rotation_limit = min(len(path) - 1, len(original.swaps))
    rotated = _rotate_controls(ir, bits, rotation_limit, model)
    # Wider gates can participate in dependency search, but the tile cost
    # model and link profiles only score one- and two-qubit factors.
    pairwise = all(len(g.wires) <= 2 for g in ir.instructions)
    if not topology_enabled or not pairwise:
        if rotated is not None:
            candidate = _materialize(*rotated, bits, model)
            remember(rotated[1], candidate[1:], rotation=rotation_limit)
            return finish(candidate)
        if len(path) - 1 >= len(original.swaps):
            remember(None, (identity, original))
            return finish((ir, identity, original))
        _combine(graph.blocking_uses, path)
        prior = _geometry(ir, path, bits, model)
        if (
            not pairwise
            or "FQ_STATEVECTOR_RANK_COSTS" in os.environ
            or not get_bool("FQ_STATEVECTOR_SHARD_COST", True)
            or joint_cost(model, bits, tuple(range(bits)), direct=True) is None
            or len(path) - 1 < bits
            or (len(path) - 1 == bits and path[0].remaining == path[bits - 1].remaining)
        ):
            result = finish(_emit(ir, path, prior))
            remember(path, result[1:])
            return result
        route = _path(_search(ir, graph, swap_budget=len(path) - 1))
        if route and len(route) <= len(path):
            route_geometry = _geometry(ir, route, bits, model)
            old_bytes, old_cost = _traffic(prior[1], model)
            new_bytes, new_cost = _traffic(route_geometry[1], model)
            if new_bytes < old_bytes and new_cost + model.launch < old_cost:
                path, prior = route, route_geometry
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

    assert links is not None

    if rotated is not None:
        # Preserve the specialized fused receive + CX schedule.
        candidate = _materialize(*rotated, bits, model)
        remember(
            rotated[1],
            (candidate[1], candidate[2]),
            rotation=rotation_limit,
        )
        return place(candidate, model, links)[1]

    # Compare every route with its placed topology key. A route that moves
    # fewer bytes across nodes wins even when its total byte count is higher.
    baseline_candidate = (ir, identity, original)
    baseline_route: list[_State] | None = None
    if len(path) - 1 < len(original.swaps):
        combined = path.copy()
        _combine(graph.blocking_uses, combined)
        baseline_candidate = _materialize(ir, combined, bits, model)
        baseline_route = combined
    baseline_key, baseline_placement = place(baseline_candidate, model, links)

    candidates: list[list[_State]] = []
    seen: set[tuple[tuple[tuple[int, ...], int], ...]] = set()

    def add_route(route: list[_State] | None) -> None:
        if not route or len(route) - 1 > len(original.swaps):
            return
        signature = tuple((stage.ranks, stage.remaining) for stage in route)
        if signature in seen:
            return
        seen.add(signature)
        candidates.append(route.copy())
        before = tuple(stage.remaining for stage in route)
        _combine(graph.blocking_uses, route)
        if tuple(stage.remaining for stage in route) != before:
            combined_signature = tuple(
                (stage.ranks, stage.remaining) for stage in route
            )
            if combined_signature not in seen:
                seen.add(combined_signature)
                candidates.append(route.copy())

    add_route(path)
    alternate = _search(ir, graph, reuse=True) if len(path) > 2 else None
    add_route(_path(alternate))

    # Between two admission thresholds every beam sees the same choices.
    # Each round spends at least one swap, so increasing the depth limit
    # alone cannot extend a path without admitting a rejected choice.
    budget = bits
    while budget <= min(len(path) - 1, 8 * bits):
        grouped, next_budget = _grouped_search(graph, budget)
        add_route(_path(grouped))
        if next_budget is None:
            break
        budget = next_budget

    if pairwise:
        from .cuts import (
            _reverse_routes,
            _routes,
            choose,
            reduce_traffic,
            retime,
        )

        budget = min(len(original.swaps), 8 * bits)
        for state in _routes(graph, budget, path):
            add_route(_path(state))
        for state in _routes(graph, budget, path, by_traffic=True):
            add_route(_path(state))
        for route in _reverse_routes(graph, min(budget, len(path) - 1)):
            add_route(route)
        for route in _reverse_routes(graph, budget, by_traffic=True):
            add_route(route)

        prior = _geometry(ir, path, bits, model)
        chosen, chosen_prior = choose(ir, graph, path.copy(), prior, model)
        add_route(chosen)
        delayed, _ = retime(ir, chosen.copy(), chosen_prior, model)
        add_route(delayed)
        reduced, _ = reduce_traffic(
            ir, graph, chosen.copy(), chosen_prior, model, len(original.swaps)
        )
        add_route(reduced)

    best_route = None
    best_candidate: Candidate = baseline_candidate
    best_key = baseline_key
    best_placement = baseline_placement
    prefer_local = projection_enabled(model, bits)
    margin = model.launch + 2 * model.shard_bytes / model.memory

    # Preserve logical qubits until the winning route and rank slots are known.
    slots: tuple[int, ...]
    best_slots: tuple[int, ...] = ()
    baseline_signature = (
        tuple((s.ranks, s.remaining) for s in baseline_route)
        if baseline_route is not None
        else None
    )
    for candidate_route in candidates:
        if baseline_signature is not None and baseline_signature == tuple(
            (s.ranks, s.remaining) for s in candidate_route
        ):
            candidate = baseline_candidate
            placed_key, slots = baseline_key, ()
        else:
            geometry = _geometry(ir, candidate_route, bits, model)
            if prefer_local and _host_floor(geometry, local, bits, model) > best_key[0]:
                continue
            candidate = (_scheduled(ir, candidate_route), *geometry)
            placed_key, slots = rank_placement(candidate, model, links, logical=True)
        better = placed_key[0] < best_key[0] or (
            placed_key[0] == best_key[0]
            and (
                placed_key[1] + margin < best_key[1]
                or (
                    abs(placed_key[1] - best_key[1]) <= margin
                    and placed_key[2:] < best_key[2:]
                )
            )
        )
        # An all-local schedule also avoids allocating exchange buffers.
        # A tile estimate alone should not reintroduce a transfer.
        if prefer_local and (placed_key[3] == 0) != (best_key[3] == 0):
            better = placed_key[3] == 0
        if better:
            best_route = candidate_route
            best_candidate = candidate
            best_key = placed_key
            best_slots = slots

    # Even the last half-shard transfer can disappear if the projected
    # prefix finishes a qubit that can stay on the host slot thereafter.
    if prefer_local and best_key[0] > 0:
        crossings = best_key[2]
        # A host qubit can remain resident across several local changes.
        # Allow one local boundary per crossing plus the projected prefix
        # and final drain. Keep short searches and total swaps bounded.
        stages = min(_MAX_HOST_STEPS, max(8, 2 * crossings + 2))
        budget = min(len(original.swaps), stages * bits)
        paths = _host_candidates(graph, budget, crossings)
        # A strict route and a commuting route can each save a crossing.
        # Allow one more tightening pass after both improve, while bounding
        # planning time independently of the original number of crossings.
        for attempt in range(3):
            prior_bytes = best_key[0]
            for host_path in paths:
                geometry = _geometry(ir, host_path, bits, model)
                # Even with a free projected first boundary, every later swap
                # on the host slot sends half a shard. Reject ties before
                # remapping gates or pricing local tiles for each permutation.
                if _host_floor(geometry, local, bits, model) >= best_key[0]:
                    continue
                host_candidate = (_scheduled(ir, host_path), *geometry)
                host_key, slots = rank_placement(
                    host_candidate, model, links, logical=True
                )
                if host_key[0] < best_key[0]:
                    best_route = host_path
                    best_candidate = host_candidate
                    best_slots = slots
                    best_key = host_key
                    break
            if attempt == 2 or best_key[0] == prior_bytes or best_key[2] == 0:
                break
            # Tightening the limit can expose a different anchor even if
            # the first improvement already used commuting controls.
            relaxed = graph.commuting
            if relaxed is None:
                break
            paths = _host_routes(relaxed, budget, crossings=best_key[2], lookahead=True)

    selected = baseline_route if best_route is None else best_route
    if best_candidate is baseline_candidate:
        if selected is None:
            remember(None, baseline_candidate[1:])
        else:
            remember(list(selected), best_placement[1:])
        return best_placement
    program, order, plan = best_candidate
    if best_slots:
        from .residency import place_slots

        _, order, plan = place_slots(order, plan, rank_order=best_slots)
    assert selected is not None
    remember(list(selected), (order, plan))
    return _remap(program, order, plan)


def _path(best: _State | None) -> list[_State]:
    path = []
    while best is not None:
        path.append(best)
        best = best.parent
    path.reverse()
    return path


def _host_floor(geometry: Geometry, local: int, bits: int, model: ShardCost) -> int:
    """Bound two-host traffic even if the first boundary is projected for free."""
    changes = [0] * bits
    swaps = geometry[1].swaps
    for swap in swaps:
        if swap.before_instruction != swaps[0].before_instruction:
            changes[swap.sharded_physical_qubit - local] += 1
    return min(changes) * (model.shard_bytes // 2)


def _materialize(
    ir: CircuitIR, path: list[_State], bits: int, model: ShardCost
) -> Candidate:
    return _emit(ir, path, _geometry(ir, path, bits, model))


def _geometry(
    ir: CircuitIR,
    path: list[_State],
    bits: int,
    model: ShardCost,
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
        and joint_cost(model, bits, tuple(range(bits)), direct=True) is not None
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


def _scheduled(ir: CircuitIR, path: list[_State]) -> CircuitIR:
    """Reorder the source instructions without changing their qubits."""
    gates: list[Instruction] = []
    pending = (1 << len(ir.instructions)) - 1
    for stage in path:
        ready = pending ^ stage.remaining
        while ready:
            bit = ready & -ready
            index = bit.bit_length() - 1
            gates.append(ir.instructions[index])
            ready ^= bit
        pending = stage.remaining
    return replace(ir, instructions=tuple(gates))


def _emit(ir: CircuitIR, path: list[_State], geometry: Geometry) -> Candidate:
    return _remap(_scheduled(ir, path), *geometry)


def _remap(
    ir: CircuitIR, order: tuple[int, ...], plan: PersistentStatevectorLayoutPlan
) -> Candidate:
    scheduled = replace(
        ir,
        instructions=tuple(remap_instruction_qubits(g, order) for g in ir.instructions),
        metadata={
            **ir.metadata,
            "statevector_dependency_scheduled": True,
            "statevector_logical_to_physical_wires": order,
        },
    )
    return scheduled, order, plan
