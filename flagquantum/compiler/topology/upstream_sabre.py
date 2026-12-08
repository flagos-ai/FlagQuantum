"""Adapt upstream Rust SABRE events to the manual routing plan contract."""

from __future__ import annotations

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
    ) -> tuple[
        list[int],
        list[list[int]],
        list[tuple[int, int]],
        list[int],
        list[int],
        list[int],
        list[int],
    ]: ...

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
    return schema is not None and schema.unitary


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
) -> SabrePlan:
    sequence, placements, swaps, offsets, anchors, initial, final = (
        target.route_static_plan(
            operands,
            19,
            initial_layout,
            restore_cost=restore_on is not None,
            orientation=orientation,
            barriers=barriers,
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
    """Build a provenance-preserving route for a static one/two-wire program."""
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
    if strategy != "sabre_layout" or not fixed.swaps:
        # A locally executable program retains its initial assignment, even
        # when the ordered device requires a repair for an individual gate.
        return fixed

    def cost(plan: SabrePlan) -> int:
        return (
            len(plan.swaps)
            + len(plan_restore_swaps(plan, coupling))
            + 2 * _count_sabre_orientation_swaps(program, topology, plan.placements)
        )

    searched = _plan_prepared_static_sabre(
        *prepared, None, restore_on=coupling, orientation=orientation, barriers=barriers
    )
    return searched if cost(searched) < cost(fixed) else fixed
