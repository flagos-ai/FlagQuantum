"""Materialize calibrated native routing plans without changing classical effects."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from flagquantum.core.classical.control import (
    instruction_condition_clauses,
    validate_classical_control,
)
from flagquantum.core.ir.circuit import CircuitIR, Instruction

from ._pipeline_selection import _has_upstream_compiler, _rust_pipeline_setting
from .routing_cost import (
    _is_routable_two_wire_gate,
    _source_routing_counts,
    _TopologyCostModel,
    emitted_link_faults,
)
from .routing_emission import _remap_instruction, _routing_metadata, _swap_instruction

if TYPE_CHECKING:
    from .routing_strategy import RoutingCostEstimate, RoutingStrategySelection

_PHASES = {
    1: "forward",
    2: "gate_restore",
    3: "final_restore",
    4: "branch_forward",
    5: "branch_restore",
}


def _try_route_calibrated_feedback(
    ir: CircuitIR, topology: _TopologyCostModel, *, strategy: str
) -> CircuitIR | None:
    rates = topology.link_error_rates
    if rates is None or _rust_pipeline_setting("FQ_RUST_DYNAMIC_PIPELINE") not in (
        None,
        "sabre",
    ):
        return None
    if not any(
        op.name == "classical_xor"
        or (op.metadata and instruction_condition_clauses(op))
        for op in ir.instructions
    ):
        return None
    if any(
        len(op.wires) > 2 or op.metadata.get("guarded_effect") for op in ir.instructions
    ):
        return None
    if _has_upstream_compiler():
        from .._native_compiler import route_calibrated_operands
    else:
        try:
            from .._rust import route_calibrated_operands
        except ModuleNotFoundError as error:
            if error.name != "flagquantum.compiler._rust":
                raise
            from .routing_emission import _route_guarded_operations

            return _route_guarded_operations(ir, topology, strategy=strategy)

    validate_classical_control(ir.instructions, n_qubits=ir.n_wires)
    before = topology.path_cache_info()
    guards = [instruction_condition_clauses(op) if op.metadata else () for op in ir]
    steps, pre_restore = route_calibrated_operands(
        ir.n_wires,
        topology.edges,
        [
            (op.wires, _is_routable_two_wire_gate(op), bool(guard))
            for op, guard in zip(ir, guards, strict=True)
        ],
        strategy == "persistent_layout",
        rates.lowest_error_path,
    )
    routed: list[Instruction] = []
    inserted = 0
    for index, phase, wires in steps:
        source = ir.instructions[index]
        guard = guards[index]
        if phase == 0:
            if source.name == "classical_xor":
                # This instruction only admits its original classical metadata.
                routed.append(source)
                continue
            output = _remap_instruction(
                source, tuple(wires), strategy=strategy, source_instruction_index=index
            )
        else:
            left, right = wires
            output = _swap_instruction(
                left,
                right,
                source,
                strategy=strategy,
                phase=_PHASES[phase],
                source_instruction_index=index,
            )
            inserted += 1
        if guard:
            output = replace(
                output,
                metadata={
                    **output.metadata,
                    **{
                        key: source.metadata[key]
                        for key in ("is_dynamic", "conditions", "condition_clauses")
                        if key in source.metadata
                    },
                    "routing_branch_anchor": index,
                },
            )
        routed.append(output)
    validate_classical_control(routed, n_qubits=ir.n_wires)
    total, forced, skipped = _source_routing_counts(ir, topology)
    metadata = _routing_metadata(
        ir=ir,
        topology=topology,
        strategy=strategy,
        topology_gate_count=total,
        routed_gate_count=forced,
        skipped_channel_count=skipped,
        inserted_swap_count=inserted,
        direction_swap_count=0,
        expected_link_faults=emitted_link_faults(routed, topology),
        initial_layout=tuple(range(ir.n_wires)),
        pre_restore_layout=tuple(pre_restore),
        path_cache_before=before,
        path_cache_after=topology.path_cache_info(),
    )
    boundaries = tuple(
        index
        for index, op in enumerate(ir.instructions)
        if op.metadata.get("is_dynamic")
    )
    metadata.update(
        dynamic_boundary_count=len(boundaries),
        dynamic_boundary_source_indices=boundaries,
        dynamic_boundary_mapping_policy="branch_entry_layout_restored_at_join",
        conditional_routing_semantics="guarded_swap_sandwich",
    )
    return replace(
        ir, instructions=tuple(routed), metadata={**ir.metadata, "routing": metadata}
    )


def _estimate_calibrated_feedback(
    source: CircuitIR, routed: CircuitIR
) -> RoutingCostEstimate:
    from .routing_strategy import RoutingCostEstimate

    metadata = routed.metadata["routing"]
    return RoutingCostEstimate(
        strategy=metadata["strategy"],
        source_instruction_count=len(source),
        estimated_instruction_count=len(routed),
        topology_gate_count=metadata["topology_gate_count"],
        routed_gate_count=metadata["routed_gate_count"],
        planned_inserted_swap_count=metadata["planned_inserted_swap_count"],
        skipped_channel_count=metadata["skipped_channel_count"],
        pre_restore_logical_to_physical=metadata["pre_restore_logical_to_physical"],
        final_logical_to_physical=metadata["final_logical_to_physical"],
        path_cache_delta=metadata["path_cache"]["delta"],
        direction_semantics=metadata["direction_semantics"],
        direction_swap_count=metadata["direction_swap_count"],
        expected_link_faults=metadata["expected_link_faults"],
    )


def _select_calibrated_feedback(
    ir: CircuitIR, topology: _TopologyCostModel
) -> tuple[CircuitIR, RoutingStrategySelection] | None:
    from .routing_strategy import (
        LINK_ERROR_ROUTING_STRATEGIES,
        RoutingStrategySelection,
        _rank_routing_candidates,
    )

    routed = {}
    candidates = {}
    for strategy in LINK_ERROR_ROUTING_STRATEGIES:
        output = _try_route_calibrated_feedback(ir, topology, strategy=strategy)
        if output is None:
            return None
        routed[strategy] = output
        candidates[strategy] = _estimate_calibrated_feedback(ir, output)
    best = _rank_routing_candidates(candidates)
    return routed[best], RoutingStrategySelection(best, candidates)
