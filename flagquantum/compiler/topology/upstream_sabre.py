"""Adapt upstream Rust SABRE events to the manual routing plan contract."""

from __future__ import annotations

from dataclasses import replace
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
            from .._upstream_compiler import PreparedTarget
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

    def place_local() -> None:
        while True:
            local = {
                index: wires
                for index in sorted(ready)
                if len(wires := tuple(physical[q] for q in instructions[index].wires))
                == 1
                or coupling.has_edge(*wires)
            }
            if not local:
                return
            for index, wires in local.items():
                ready.remove(index)
                sequence.append(index)
                placements[index] = wires
                for successor in successors[index]:
                    pending[successor] -= 1
                    if not pending[successor]:
                        ready.add(successor)

    for left, right in swaps:
        if not coupling.has_edge(left, right):
            raise RuntimeError(
                "native routing refinement emitted a SWAP outside the topology"
            )
        place_local()
        offsets.append(len(sequence))
        anchors.append(min(ready, default=sequence[-1] if sequence else 0))
        logical_left = physical.index(left)
        logical_right = physical.index(right)
        physical[logical_left], physical[logical_right] = right, left
    place_local()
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


def _plan_upstream_sabre_candidate(
    program: CircuitIR, topology: _TopologyCostModel, strategy: str
) -> SabrePlan | None:
    """Rank native layouts by the emitted SWAPs, including output restoration."""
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
        target, _ = prepared
        instructions = (
            program.instructions
            if fixed_output_search
            else tuple(reversed(program.instructions))
        )
        pairs = [
            (op.wires[0], op.wires[1]) for op in instructions if len(op.wires) == 2
        ]
        swaps = target.shorten_manual_route(pairs, best_cost, fixed_output_search)
        if swaps is not None:
            refined = _emit_refined_trace(instructions, coupling, identity, swaps)
            if not fixed_output_search:
                refined = _reverse_trace(refined)
            if refined.final_logical_to_physical != identity or len(swaps) >= best_cost:
                raise RuntimeError(
                    "native routing refinement exceeded its layout or cost bound"
                )
            best = _retain_terminal_restore(refined, coupling)
            best_cost = len(swaps)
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
