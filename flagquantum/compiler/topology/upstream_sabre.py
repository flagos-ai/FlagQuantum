"""Adapt upstream Rust SABRE events to the manual routing plan contract."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache
from os import getpid
from threading import local
from typing import Protocol, cast

from flagquantum.core.classical.control import (
    CLASSICAL_CONTROL_KEYS,
    is_classical_control_instruction,
)
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.operators.schema import get_operator_schema

from ..lowering.operand_semantics import _operand_symmetry
from ..optimization.ordering_barrier import is_ordering_barrier
from ..topology._pipeline_selection import _has_rust_compiler
from .coupling import CouplingMap
from .routing_cost import _count_sabre_orientation_swaps, _TopologyCostModel
from .sabre import (
    SabrePlan,
    _build_sabre_dependencies,
    _NativeSabrePlan,
    _planning_coupling,
    _validated_layout,
    plan_restore_swaps,
)

_Operands = list[tuple[int, ...]]
_Orientation = tuple[tuple[tuple[int, int], ...], tuple[bool, ...]]


class _PreparedSabre(Protocol):
    def route_static_plan(
        self,
        operands: _Operands,
        seed: int,
        initial_layout: tuple[int, ...] | None,
        *,
        restore_cost: bool = False,
        orientation: _Orientation | None = None,
        barriers: tuple[int, ...] = (),
        cost_ceiling: int | None = None,
    ) -> tuple[
        list[int],
        list[list[int]],
        list[tuple[int, int]],
        list[int],
        list[int],
        list[int],
        list[int],
    ]: ...

    def shorten_manual_route(
        self, interactions: list[tuple[int, int]], incumbent: int, identity_output: bool
    ) -> list[tuple[int, int]] | None: ...

    def restore_static_layout(
        self, layout: tuple[int, ...], incumbent: int
    ) -> list[tuple[int, int]] | None: ...


_prepared_sabre = local()


def _upstream_sabre_target(coupling: CouplingMap) -> _PreparedSabre | None:
    key = (getpid(), coupling)
    if getattr(_prepared_sabre, "key", None) != key:
        try:
            from .._native_compiler import PreparedTarget
        except ImportError:
            return None

        visited = {0}
        frontier = [0]
        while frontier:
            for neighbor in coupling.neighbors(frontier.pop()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    frontier.append(neighbor)
        if len(visited) == coupling.n_qubits:
            edges = tuple(edge for a, b in coupling.edges for edge in ((a, b), (b, a)))
            _prepared_sabre.target = PreparedTarget(coupling.n_qubits, edges, ["cx"])
        else:
            # Component routing has different constraints from a connected target.
            _prepared_sabre.target = None
        _prepared_sabre.key = key
    return cast(_PreparedSabre | None, _prepared_sabre.target)


def _supports_static_operand(op: Instruction) -> bool:
    if is_ordering_barrier(op):
        # The IR's dynamic marker admits an ordering directive. Actual classical
        # reads or writes still require the control-flow planner.
        return bool(op.wires) and all(
            key not in op.metadata
            for key in CLASSICAL_CONTROL_KEYS
            if key != "is_dynamic"
        )
    if (
        len(op.wires) not in (1, 2)
        or op.metadata.get("is_channel")
        or (op.metadata and is_classical_control_instruction(op))
    ):
        return False
    schema = get_operator_schema(op.name)
    return (schema is not None and schema.unitary) or (
        op.name == "unitary" and op.matrix is not None
    )


def _prepare_static_sabre(
    program: CircuitIR, coupling: CouplingMap
) -> tuple[_PreparedSabre, _Operands] | None:
    instructions = program.instructions
    if not instructions or not all(map(_supports_static_operand, instructions)):
        return None
    planning = _planning_coupling(coupling, program.n_wires)
    if not planning.edges:
        return None
    target = _upstream_sabre_target(planning)
    if target is None:
        return None
    return target, [op.wires for op in instructions]


def _plan_prepared_static_sabre(
    target: _PreparedSabre,
    operands: _Operands,
    initial_layout: tuple[int, ...] | None,
    *,
    restore_on: CouplingMap | None = None,
    orientation: _Orientation | None = None,
    barriers: tuple[int, ...] = (),
    cost_ceiling: int | None = None,
) -> SabrePlan:
    sequence, placements, swaps, offsets, anchors, initial, final = (
        target.route_static_plan(
            operands,
            19,
            initial_layout,
            restore_cost=restore_on is not None,
            orientation=orientation,
            barriers=barriers,
            cost_ceiling=cost_ceiling,
        )
    )
    fields = (
        tuple(sequence),
        tuple(map(tuple, placements)),
        tuple(swaps),
        tuple(offsets),
        tuple(anchors),
        tuple(initial),
        tuple(final),
    )
    plan = SabrePlan(*fields)
    if restore_on is None:
        return plan
    restore = plan_restore_swaps(plan, restore_on)
    if restore:
        shorter = target.restore_static_layout(
            plan.final_logical_to_physical, len(restore)
        )
        if shorter is not None:
            anchor = plan.swap_anchors[0] if plan.swap_anchors else 0
            restore = tuple((left, right, anchor) for left, right in shorter)
    return _NativeSabrePlan(
        *fields,
        _restore_topology=(restore_on.n_qubits, restore_on.edges),
        _restoration=restore,
    )


def _plan_upstream_static_sabre(
    program: CircuitIR,
    coupling: CouplingMap,
    initial_layout: tuple[int, ...] | None,
) -> SabrePlan | None:
    """Build a provenance-preserving route for a static program with one- and two-qubit gates."""
    prepared = _prepare_static_sabre(program, coupling)
    if prepared is None:
        return None
    if initial_layout is not None:
        initial_layout = _validated_layout(initial_layout, program.n_wires)
    return _plan_prepared_static_sabre(
        *prepared, initial_layout, barriers=_ordering_barriers(program)
    )


def _ordering_barriers(program: CircuitIR) -> tuple[int, ...]:
    return tuple(index for index, op in enumerate(program) if is_ordering_barrier(op))


def _emit_refined_trace(
    instructions: tuple[Instruction, ...],
    coupling: CouplingMap,
    identity: tuple[int, ...],
    swaps: list[tuple[int, int]],
) -> SabrePlan:
    """Recover the placements and source anchors from a bounded SWAP search."""
    successors, indegrees = _build_sabre_dependencies(instructions)
    pending = list(indegrees)
    ready = {index for index, count in enumerate(pending) if not count}
    sequence: list[int] = []
    placements: list[tuple[int, ...]] = [()] * len(instructions)
    physical = list(identity)
    offsets: list[int] = []
    anchors: list[int] = []

    # Only operations on a moved logical qubit can become executable.
    # Keep each ready wave sorted to preserve the original source anchors.
    logical = list(identity)
    blocked: dict[int, int] = {}

    def place_local(wave: set[int]) -> None:
        while wave:
            following: set[int] = set()
            for index in sorted(wave):
                operands = instructions[index].wires
                wires = tuple(physical[q] for q in operands)
                if len(wires) == 2 and not coupling.has_edge(*wires):
                    for q in operands:
                        blocked[q] = index
                    continue
                for q in operands:
                    blocked.pop(q, None)
                ready.remove(index)
                sequence.append(index)
                placements[index] = wires
                for successor in successors[index]:
                    pending[successor] -= 1
                    if not pending[successor]:
                        ready.add(successor)
                        following.add(successor)
            wave = following

    place_local(ready.copy())
    for left, right in swaps:
        if not coupling.has_edge(left, right):
            raise RuntimeError(
                "native routing refinement emitted a SWAP outside the topology"
            )
        offsets.append(len(sequence))
        anchors.append(min(ready, default=sequence[-1] if sequence else 0))
        a, b = logical[left], logical[right]
        physical[a], physical[b] = right, left
        logical[left], logical[right] = b, a
        place_local({blocked[q] for q in (a, b) if q in blocked})
    if len(sequence) != len(instructions):
        raise RuntimeError("native routing refinement did not place all instructions")
    return SabrePlan(
        tuple(sequence),
        tuple(placements),
        tuple(swaps),
        tuple(offsets),
        tuple(anchors),
        identity,
        tuple(physical),
    )


def _reverse_trace(plan: SabrePlan) -> SabrePlan:
    last = len(plan.sequence) - 1
    return SabrePlan(
        tuple(last - index for index in reversed(plan.sequence)),
        tuple(reversed(plan.placements)),
        tuple(reversed(plan.swaps)),
        tuple(last + 1 - offset for offset in reversed(plan.swap_placements)),
        tuple(last - index for index in reversed(plan.swap_anchors)),
        plan.final_logical_to_physical,
        plan.initial_logical_to_physical,
    )


def _retain_terminal_restore(
    plan: SabrePlan, coupling: CouplingMap
) -> _NativeSabrePlan:
    # A trace constructed from a fixed output can contain SWAPs after the last
    # source operation. Keep them in the restore suffix of the emission plan.
    cut = (
        plan.swap_placements.index(len(plan.sequence))
        if len(plan.sequence) in plan.swap_placements
        else len(plan.swaps)
    )
    before_restore = list(plan.final_logical_to_physical)
    suffix = tuple(
        (left, right, anchor)
        for (left, right), anchor in zip(
            plan.swaps[cut:], plan.swap_anchors[cut:], strict=True
        )
    )
    for left, right, _ in reversed(suffix):
        logical_left = before_restore.index(left)
        logical_right = before_restore.index(right)
        before_restore[logical_left], before_restore[logical_right] = right, left
    return _NativeSabrePlan(
        plan.sequence,
        plan.placements,
        plan.swaps[:cut],
        plan.swap_placements[:cut],
        plan.swap_anchors[:cut],
        plan.initial_logical_to_physical,
        tuple(before_restore),
        _restore_topology=(coupling.n_qubits, coupling.edges),
        _restoration=suffix,
    )


def _planned_depth(plan: SabrePlan, coupling: CouplingMap) -> int:
    """Schedule the placed operations and both ends of the physical route."""
    layers = [0] * len(plan.initial_logical_to_physical)

    def place(wires: tuple[int, ...]) -> None:
        layer = 1 + max(layers[wire] for wire in wires)
        for wire in wires:
            layers[wire] = layer

    swap_index = 0
    for offset, source in enumerate(plan.sequence):
        while (
            swap_index < len(plan.swaps) and plan.swap_placements[swap_index] == offset
        ):
            place(plan.swaps[swap_index])
            swap_index += 1
        place(plan.placements[source])
    for left, right, _ in plan_restore_swaps(plan, coupling):
        place((left, right))
    return max(layers)


def _fixed_route_from_output(
    prepared: tuple[_PreparedSabre, _Operands],
    identity: tuple[int, ...],
    coupling: CouplingMap,
    barriers: tuple[int, ...],
    cost_ceiling: int,
) -> SabrePlan:
    target, operands = prepared
    size = len(operands)
    reverse = _plan_prepared_static_sabre(
        target,
        list(reversed(operands)),
        identity,
        restore_on=coupling,
        barriers=tuple(size - 1 - index for index in reversed(barriers)),
        cost_ceiling=cost_ceiling,
    )
    restore = plan_restore_swaps(reverse, coupling)
    # Reversing a restored word preserves both public layouts. The reverse
    # restoration becomes physical prefix SWAPs in the forward direction.
    restored = replace(
        reverse,
        swaps=reverse.swaps + tuple((left, right) for left, right, _ in restore),
        swap_placements=reverse.swap_placements + (size,) * len(restore),
        swap_anchors=reverse.swap_anchors + tuple(anchor for _, _, anchor in restore),
        final_logical_to_physical=identity,
    )
    return _retain_terminal_restore(_reverse_trace(restored), coupling)


def _shorter_trace(
    program: CircuitIR,
    graph: CouplingMap,
    incumbent: int,
    fixed: bool,
    search: Callable[[list[tuple[int, int]], int, bool], list[tuple[int, int]] | None],
) -> SabrePlan | None:
    """Search from the fixed end and replay with all source instructions."""
    instructions = (
        program.instructions if fixed else tuple(reversed(program.instructions))
    )
    pairs = [(op.wires[0], op.wires[1]) for op in instructions if len(op.wires) == 2]
    swaps = search(pairs, incumbent, fixed)
    if swaps is None:
        return None
    identity = tuple(range(program.n_wires))
    trace = _emit_refined_trace(instructions, graph, identity, swaps)
    if not fixed:
        trace = _reverse_trace(trace)
    if trace.final_logical_to_physical != identity or len(swaps) >= incumbent:
        raise RuntimeError(
            "native routing refinement exceeded its layout or cost bound"
        )
    return _retain_terminal_restore(trace, graph)


@cache
def _layout_random_streams() -> tuple[bytes, ...]:
    """One high byte per draw preserves Random.shuffle's small-list tie order."""
    from random import Random

    streams = []
    for seed in range(3):
        rng = Random(seed)
        streams.append(bytes(rng.getrandbits(8) for _ in range(512)))
    return tuple(streams)


def _compact_layout_plan(
    program: CircuitIR, graph: CouplingMap, fixed: bool
) -> SabrePlan | None:
    """Select a restored layout without rerouting the winning placement."""
    from .._rust import manual_layout_trials
    from .sabre import SABRE_LAYOUT_ROUNDS, _plan_sabre_trial, _restored_swap_count

    if not 2 <= program.n_wires <= 10 or len(program) > 64:
        return None
    trials = manual_layout_trials(
        program.n_wires,
        graph.edges,
        [op.wires for op in program],
        _layout_random_streams(),
        0 if fixed else SABRE_LAYOUT_ROUNDS,
    )
    if trials is None:
        return None
    winner = None
    best = None
    for cost, order, placement, swaps, offsets, anchors, initial, final in trials:
        plan = SabrePlan(
            tuple(order),
            tuple(map(tuple, placement)),
            tuple(swaps),
            tuple(offsets),
            tuple(anchors),
            tuple(initial),
            tuple(final),
        )
        # The layered lookahead is the last trial in the original ordering.
        # It may improve the incumbent but never changes the next sweep.
        if swaps:
            layered = _plan_sabre_trial(
                program,
                graph,
                initial_layout=plan.initial_logical_to_physical,
                committed_swap_limit=cost,
                layer_lookahead=True,
            )
            if layered is not None:
                score = _restored_swap_count(layered, graph)
                if score < cost:
                    plan, cost = layered, score
        if best is None or cost < best:
            best, winner = cost, plan
    return winner


def _plan_local_manual(
    program: CircuitIR, topology: _TopologyCostModel, strategy: str
) -> SabrePlan | None:
    """Refine an explicit SABRE request without the reference extension."""

    from .routing_strategy import _plan_sabre_for_topology
    from .sabre import plan_sabre_layout

    if (
        topology.link_error_rates is not None
        or not _has_rust_compiler()
        or not program.instructions
        or not all(map(_supports_static_operand, program.instructions))
    ):
        return None
    width = program.n_wires
    coupling = topology.weak_coupling
    graph = _planning_coupling(coupling, width)
    identity = tuple(range(width))
    fixed = strategy != "sabre_layout"
    constrained = topology.is_ordered or bool(_ordering_barriers(program))
    plan = None if constrained else _compact_layout_plan(program, graph, fixed)
    if plan is None:
        initial = identity if fixed else plan_sabre_layout(program, coupling)
        plan = _plan_sabre_for_topology(program, topology, initial)
    if constrained:
        return plan
    bound = len(plan.swaps) + len(plan_restore_swaps(plan, coupling))
    if not bound:
        return plan
    from .._rust import restore_static_layout, route_static_sabre, shorten_manual_route

    # Route from the output. With a fixed input, undo the residual layout
    # before reversing so the correction becomes a physical prefix.
    backward = tuple(reversed(program.instructions))
    events, layout = route_static_sabre(
        [graph.neighbors(q) for q in identity],
        [op.wires for op in backward],
        19,
        16,
    )
    swaps = [(w[0], w[1]) for index, w in events if index is None]
    if fixed and len(swaps) <= bound:
        restore = restore_static_layout(layout, graph.edges, len(swaps))
        swaps.extend(swaps[::-1] if restore is None else restore)
    if len(swaps) <= bound:
        reverse = _emit_refined_trace(backward, graph, identity, swaps)
        forward = _reverse_trace(reverse)
        if fixed and forward.initial_logical_to_physical != identity:
            raise RuntimeError("reverse SABRE failed to restore the fixed input")
        candidate = _retain_terminal_restore(forward, coupling)
        depth = _planned_depth(candidate, coupling)
        previous = _planned_depth(plan, coupling)
        if depth < previous or (depth == previous and len(swaps) < bound):
            plan, bound = candidate, len(swaps)
    if fixed and width <= 6:
        closed = _plan_local_closed_route(program, topology)
        if closed is not None:
            cost = len(closed.swaps) + len(plan_restore_swaps(closed, coupling))
            if cost <= bound and _planned_depth(closed, coupling) < _planned_depth(
                plan, coupling
            ):
                plan, bound = closed, cost
    if width > 10 or bound < 2:
        return plan

    def search(
        pairs: list[tuple[int, int]], limit: int, restore: bool
    ) -> list[tuple[int, int]] | None:
        result: list[tuple[int, int]] | None = shorten_manual_route(
            width, graph.edges, pairs, limit, restore
        )
        return result

    # Avoid a second exponential search for long closed routes already
    # handled by the bounded placement frontier.
    shorter = (
        _shorter_trace(program, coupling, bound, fixed, search)
        if width <= 6 and not (fixed and 12 <= bound <= 24 and len(program) <= 32)
        else None
    )
    depth = _planned_depth(plan, coupling)
    if shorter is not None and _planned_depth(shorter, coupling) <= depth:
        plan = shorter
        depth = _planned_depth(plan, coupling)
        bound = len(plan.swaps) + len(plan_restore_swaps(plan, coupling))
    if not 2 <= bound <= 32 or len(program) > 32:
        return plan
    return _refine_manual_frontier(program, coupling, graph, fixed, plan, bound, depth)


def _refine_manual_frontier(
    program: CircuitIR,
    coupling: CouplingMap,
    graph: CouplingMap,
    fixed: bool,
    plan: SabrePlan,
    bound: int,
    depth: int,
) -> SabrePlan:
    """Replay bounded alternatives on the induced graph and price the complete route."""
    from .._rust import manual_frontier

    width = program.n_wires
    identity = tuple(range(width))
    max_depth = depth + (1 if fixed else 3)
    for reverse in (True, False) if fixed else (True,):
        source = (
            tuple(reversed(program.instructions)) if reverse else program.instructions
        )
        result = manual_frontier(
            width, graph.edges, [op.wires for op in source], fixed, bound, max_depth
        )
        if result is None:
            continue
        path, timing = result
        trace = _emit_refined_trace(source, graph, identity, path)
        if timing is not None:
            order, placements, offsets, anchors = timing
            trace = replace(
                trace,
                sequence=tuple(order),
                placements=tuple(map(tuple, placements)),
                swap_placements=tuple(offsets),
                swap_anchors=tuple(anchors),
            )
        if reverse:
            trace = _reverse_trace(trace)
        if trace.final_logical_to_physical != identity or (
            fixed and trace.initial_logical_to_physical != identity
        ):
            raise RuntimeError("manual frontier changed a fixed endpoint")
        candidate = _retain_terminal_restore(trace, coupling)
        height = _planned_depth(candidate, coupling)
        # Charge at most three layers (one decomposed SWAP) for free inputs.
        # Fixed inputs share a one-layer allowance across both directions.
        if height > max_depth or (height > depth and len(path) >= bound):
            continue
        if (len(path), height) < (bound, depth):
            plan, bound, depth = candidate, len(path), height
    return plan


def _plan_upstream_sabre_candidate(
    program: CircuitIR, topology: _TopologyCostModel, strategy: str
) -> SabrePlan | None:
    """Rank native layouts by the emitted SWAPs, including output restoration."""
    from ._pipeline_selection import _has_upstream_compiler

    if not _has_upstream_compiler():
        return _plan_local_manual(program, topology, strategy)
    coupling = topology.weak_coupling
    identity = tuple(range(program.n_wires))
    prepared = _prepare_static_sabre(program, coupling)
    if prepared is None:
        return None
    orientation = (
        (
            topology.edges,
            tuple(
                len(op.wires) == 2 and _operand_symmetry(op) is False for op in program
            ),
        )
        if topology.is_ordered
        else None
    )
    barriers = _ordering_barriers(program)
    fixed = _plan_prepared_static_sabre(
        *prepared,
        identity,
        restore_on=coupling,
        orientation=orientation,
        barriers=barriers,
    )
    if not fixed.swaps:
        # A locally executable program retains its initial assignment, even
        # when the ordered device requires a repair for an individual gate.
        return fixed

    def cost(plan: SabrePlan) -> int:
        return (
            len(plan.swaps)
            + len(plan_restore_swaps(plan, coupling))
            + 2 * _count_sabre_orientation_swaps(program, topology, plan.placements)
        )

    fixed_output_search = strategy != "sabre_layout"
    best = fixed
    best_cost = cost(fixed)
    if not fixed_output_search:
        # SABRE can start from the caller's output layout, then reverse the
        # trace. This provides an incumbent with a known identity output.
        reverse = _plan_prepared_static_sabre(
            prepared[0],
            list(reversed(prepared[1])),
            identity,
            barriers=tuple(len(program) - 1 - index for index in reversed(barriers)),
        )
        reverse = _retain_terminal_restore(_reverse_trace(reverse), coupling)
        reverse_cost = cost(reverse)
        if reverse_cost < best_cost:
            best, best_cost = reverse, reverse_cost
        searched = _plan_prepared_static_sabre(
            *prepared,
            None,
            restore_on=coupling,
            orientation=orientation,
            barriers=barriers,
            cost_ceiling=best_cost,
        )
        searched_cost = cost(searched)
        if searched_cost < best_cost:
            best, best_cost = searched, searched_cost

    # The finite search is deliberately bounded to compact, unweighted circuits.
    # Its result is installed only if it reduces the emitted SWAP count.
    if (
        program.n_wires <= 6
        and best_cost > 1
        and not topology.is_ordered
        and not barriers
    ):
        refined = _shorter_trace(
            program,
            coupling,
            best_cost,
            fixed_output_search,
            prepared[0].shorten_manual_route,
        )
        if refined is not None:
            best = refined
            best_cost = cost(best)
    if fixed_output_search and not topology.is_ordered:
        from_output = _fixed_route_from_output(
            prepared, identity, coupling, barriers, cost_ceiling=best_cost + 1
        )
        output_cost = cost(from_output)
        if output_cost <= best_cost:
            output_depth = _planned_depth(from_output, coupling)
            best_depth = _planned_depth(best, coupling)
            if output_depth <= best_depth and (output_cost, output_depth) < (
                best_cost,
                best_depth,
            ):
                best = from_output
    return best


def _plan_local_closed_route(
    program: CircuitIR, topology: _TopologyCostModel
) -> SabrePlan | None:
    """Use a closed Rust route for automatic undirected, static placement."""

    if (
        topology.is_ordered
        or topology.link_error_rates is not None
        or not _has_rust_compiler()
        or not all(
            _supports_static_operand(op) and not is_ordering_barrier(op)
            for op in program
        )
    ):
        return None
    pairs = [op.wires for op in program if len(op.wires) == 2]
    coupling = topology.weak_coupling
    if not pairs or all(coupling.has_edge(*pair) for pair in pairs):
        return None
    from .._rust import restored_candidates, retime_closed_trace

    graph = _planning_coupling(coupling, program.n_wires)
    # Include local gates when scoring tied routes. Materialize the full
    # placement and source anchors only for the selected closed route.
    operands = [op.wires for op in program]
    candidates = restored_candidates(program.n_wires, graph.edges, operands)
    if not candidates:
        return None
    identity = tuple(range(program.n_wires))
    swaps = candidates[0]
    timing = (
        retime_closed_trace(program.n_wires, graph.edges, operands, swaps)
        if swaps and len(pairs) < len(operands)
        else None
    )
    if timing is None:
        trace = _emit_refined_trace(program.instructions, graph, identity, swaps)
    else:
        sequence, placements, offsets, anchors = timing
        trace = SabrePlan(
            tuple(sequence),
            tuple(tuple(wires) for wires in placements),
            tuple(swaps),
            tuple(offsets),
            tuple(anchors),
            identity,
            identity,
        )
    if trace.final_logical_to_physical != identity:
        raise RuntimeError("Rust routing did not restore the output layout")
    return _retain_terminal_restore(trace, coupling)
