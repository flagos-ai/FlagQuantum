"""Adapt upstream Rust SABRE events to the manual routing plan contract."""

from __future__ import annotations

from os import getpid
from threading import local
from typing import Protocol, cast

from flagquantum.core.classical.control import is_classical_control_instruction
from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.core.operators.schema import get_operator_schema

from ..optimization.ordering_barrier import is_ordering_barrier
from .coupling import CouplingMap
from .routing_cost import _count_sabre_orientation_swaps, _TopologyCostModel
from .sabre import (
    SabrePlan,
    _build_sabre_dependencies,
    _planning_coupling,
    _validated_layout,
    plan_restore_swaps,
)


class _PreparedSabre(Protocol):
    def route_static_indices(
        self,
        operands: list[tuple[int, ...]],
        seed: int,
        initial_layout: tuple[int, ...] | None,
    ) -> tuple[list[tuple[int | None, list[int]]], list[int], list[int]]: ...


_prepared_sabre = local()


def _upstream_sabre_target(coupling: CouplingMap) -> _PreparedSabre | None:
    key = (getpid(), coupling)
    if getattr(_prepared_sabre, "key", None) != key:
        from .._upstream_compiler import PreparedTarget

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


def _plan_upstream_static_sabre(
    program: CircuitIR,
    coupling: CouplingMap,
    initial_layout: tuple[int, ...] | None,
) -> SabrePlan | None:
    """Build a provenance-preserving route for a static one/two-wire program."""
    instructions = program.instructions
    if not instructions or any(
        len(op.wires) not in (1, 2)
        or op.metadata.get("is_channel")
        or is_ordering_barrier(op)
        or (op.metadata and is_classical_control_instruction(op))
        or (schema := get_operator_schema(op.name)) is None
        or not schema.unitary
        for op in instructions
    ):
        return None
    planning = _planning_coupling(coupling, program.n_wires)
    if not planning.edges:
        return None
    initial_layout = (
        None
        if initial_layout is None
        else _validated_layout(initial_layout, program.n_wires)
    )
    target = _upstream_sabre_target(planning)
    if target is None:
        return None
    events, initial, final = target.route_static_indices(
        [op.wires for op in instructions], 19, initial_layout
    )
    placements = [()] * len(instructions)
    sequence: list[int] = []
    swaps: list[tuple[int, int]] = []
    offsets: list[int] = []
    anchors: list[int] = []
    successors, indegrees = _build_sabre_dependencies(instructions)
    pending = list(indegrees)
    front = {index for index, degree in enumerate(pending) if degree == 0}
    physical = list(initial)
    logical = [0] * len(initial)
    for wire, slot in enumerate(initial):
        logical[slot] = wire
    for source, wires in events:
        if source is None:
            left, right = wires
            if not planning.has_edge(left, right):
                raise RuntimeError("native SABRE emitted a SWAP outside the topology")
            if offsets and offsets[-1] == len(sequence):
                anchor = anchors[-1]
            else:
                anchor = min(
                    (
                        index
                        for index in front
                        if len(instructions[index].wires) == 2
                        and not planning.has_edge(
                            *(physical[q] for q in instructions[index].wires)
                        )
                    ),
                    default=None,
                )
                if anchor is None:
                    raise RuntimeError(
                        "native SABRE emitted a SWAP without a blocked operation"
                    )
            swaps.append((left, right))
            offsets.append(len(sequence))
            anchors.append(anchor)
            physical[logical[left]], physical[logical[right]] = right, left
            logical[left], logical[right] = logical[right], logical[left]
            continue
        expected = tuple(physical[q] for q in instructions[source].wires)
        if source not in front or tuple(wires) != expected:
            raise RuntimeError(
                "native SABRE changed instruction dependencies or placement"
            )
        if len(expected) == 2 and not planning.has_edge(*expected):
            raise RuntimeError(
                "native SABRE emitted an interaction outside the topology"
            )
        front.remove(source)
        for successor in successors[source]:
            pending[successor] -= 1
            if pending[successor] == 0:
                front.add(successor)
        sequence.append(source)
        placements[source] = expected
    if len(sequence) != len(instructions) or physical != final:
        raise RuntimeError("native SABRE changed instruction count or final layout")
    return SabrePlan(
        tuple(sequence),
        tuple(placements),
        tuple(swaps),
        tuple(offsets),
        tuple(anchors),
        tuple(initial),
        tuple(final),
    )


def _plan_upstream_sabre_candidate(
    program: CircuitIR, topology: _TopologyCostModel, strategy: str
) -> SabrePlan | None:
    """Rank native layouts by the emitted SWAPs, including output restoration."""
    coupling = topology.weak_coupling
    identity = tuple(range(program.n_wires))
    fixed = _plan_upstream_static_sabre(program, coupling, identity)
    if fixed is None or strategy != "sabre_layout":
        return fixed

    # Identity keeps an already legal program unchanged and is the incumbent
    # when alternative layouts offer no saving after returning outputs home.
    def cost(plan: SabrePlan) -> int:
        return (
            len(plan.swaps)
            + len(plan_restore_swaps(plan, coupling))
            + 2 * _count_sabre_orientation_swaps(program, topology, plan.placements)
        )

    fixed_cost = cost(fixed)
    if fixed_cost == 0:
        return fixed
    searched = _plan_upstream_static_sabre(program, coupling, None)
    assert searched is not None
    return searched if cost(searched) < fixed_cost else fixed
