"""Materialize branch-local native SABRE routes in the existing CircuitIR."""

from __future__ import annotations

from dataclasses import replace

from flagquantum.core.classical.control import (
    instruction_condition_clauses,
    validate_classical_control,
)
from flagquantum.core.ir.circuit import CircuitIR, Instruction

from ..optimization.ordering_barrier import is_ordering_barrier
from .routing_cost import _source_routing_counts, _TopologyCostModel
from .routing_emission import _remap_instruction, _routing_metadata, _swap_instruction
from .sabre import _classical_accesses, _planning_coupling


def _guarded_branch_word(
    instructions: tuple[Instruction, ...],
    anchor: int,
    length: int,
    steps: list[tuple[int, int, list[int]]],
) -> list[Instruction]:
    guard = {
        key: instructions[anchor].metadata[key]
        for key in ("is_dynamic", "conditions", "condition_clauses")
        if key in instructions[anchor].metadata
    }
    word = []
    for index, phase, physical in steps:
        source = instructions[index]
        if phase == 0:
            emitted = _remap_instruction(
                source,
                tuple(physical),
                strategy="sabre",
                source_instruction_index=index,
            )
        else:
            left, right = physical
            emitted = _swap_instruction(
                left,
                right,
                source,
                strategy="sabre",
                phase="branch_forward" if phase == 1 else "branch_restore",
                source_instruction_index=index,
            )
            emitted = replace(emitted, metadata={**emitted.metadata, **guard})
        if length > 1:
            emitted = replace(
                emitted,
                metadata={**emitted.metadata, "routing_branch_anchor": anchor},
            )
        word.append(emitted)
    return word


def _try_route_dynamic_sabre(
    ir: CircuitIR,
    topology: _TopologyCostModel,
    *,
    path_cache_before: dict[str, int],
) -> CircuitIR | None:
    """Route one-bit guarded gates, preserving the outer layout at each join."""
    if not any(op.name == "measure" for op in ir.instructions):
        return None
    if any(
        not 1 <= len(op.wires) <= 2
        or op.name == "classical_xor"
        or op.metadata.get("guarded_effect")
        or op.metadata.get("is_channel")
        or is_ordering_barrier(op)
        for op in ir.instructions
    ):
        return None
    validate_classical_control(ir.instructions, n_qubits=ir.n_wires)
    accesses = [_classical_accesses(op) for op in ir.instructions]
    read_counts = [len(reads) for _, reads in accesses]
    if max(read_counts, default=0) != 1:
        return None
    try:
        from .._rust import route_dynamic_sabre
    except ImportError:
        return None

    classical = []
    for instruction, (written, reads) in zip(ir.instructions, accesses, strict=True):
        guard = None
        if reads:
            clauses = instruction_condition_clauses(instruction)
            value = bool(clauses[0][0][1]) if len(clauses) == 1 else None
            guard = (reads[0], value)
        classical.append((written, guard))
    coupling = _planning_coupling(topology.weak_coupling, ir.n_wires)
    events, layout, branches = route_dynamic_sabre(
        [coupling.neighbors(qubit) for qubit in range(ir.n_wires)],
        [op.wires for op in ir.instructions],
        classical,
        19,
        4,
    )
    branch_routes = {index: (length, steps) for index, length, steps in branches}
    strategy = "sabre"
    routed: list[Instruction] = []
    # A global swap precedes an emitted source operation. Reverse global
    # swaps at exit. Branch-local swaps inherit the guarded gate's predicate.
    pending: list[tuple[int, int]] = []
    outer: list[tuple[tuple[int, int], int]] = []
    events = iter(events)
    for index, event_wires in events:
        if index is None:
            left, right = event_wires
            pending.append((left, right))
            continue
        source = ir.instructions[index]
        for edge in pending:
            routed.append(
                _swap_instruction(
                    *edge,
                    source,
                    strategy=strategy,
                    phase="forward",
                    source_instruction_index=index,
                )
            )
            outer.append((edge, index))
        pending.clear()
        if branch := branch_routes.get(index):
            length, steps = branch
            routed.extend(_guarded_branch_word(ir.instructions, index, length, steps))
            for member in range(index + 1, index + length):
                follower = next(events, None)
                if follower is None or follower[0] != member:
                    raise RuntimeError("native SABRE split a guarded source block")
        else:
            routed.append(
                _remap_instruction(
                    source,
                    tuple(event_wires),
                    strategy=strategy,
                    source_instruction_index=index,
                )
            )

    if pending:
        raise RuntimeError("native dynamic SABRE left a forward SWAP without a source")
    for edge, index in reversed(outer):
        routed.append(
            _swap_instruction(
                *edge,
                ir.instructions[index],
                strategy=strategy,
                phase="final_restore",
                source_instruction_index=index,
            )
        )
    validate_classical_control(routed, n_qubits=ir.n_wires)
    total, forced, skipped = _source_routing_counts(ir, topology)
    branch_swap_count = sum(len(steps) - length for _, length, steps in branches)
    routing = _routing_metadata(
        ir=ir,
        topology=topology,
        strategy=strategy,
        topology_gate_count=total,
        routed_gate_count=forced,
        skipped_channel_count=skipped,
        inserted_swap_count=2 * len(outer) + branch_swap_count,
        direction_swap_count=0,
        expected_link_faults=None,
        initial_layout=tuple(range(ir.n_wires)),
        pre_restore_layout=tuple(layout),
        path_cache_before=path_cache_before,
        path_cache_after=topology.path_cache_info(),
    )
    boundaries = tuple(
        index
        for index, op in enumerate(ir.instructions)
        if op.metadata.get("is_dynamic")
    )
    routing.update(
        dynamic_boundary_count=len(boundaries),
        dynamic_boundary_source_indices=boundaries,
        dynamic_boundary_mapping_policy="branch_entry_layout_restored_at_join",
        conditional_routing_semantics="guarded_swap_sandwich",
    )
    return replace(
        ir,
        instructions=tuple(routed),
        metadata=dict(ir.metadata) | {"routing": routing},
    )
