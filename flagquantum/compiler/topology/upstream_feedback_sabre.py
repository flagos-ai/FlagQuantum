"""Preserve CircuitIR instructions while routing feedback in upstream SABRE."""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol, cast

from flagquantum.core.classical.control import (
    instruction_condition_clauses,
    validate_classical_control,
)
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.operators.schema import get_operator_schema

from ..artifacts.upstream_feedback_compilation import _encode_feedback
from ..artifacts.upstream_static_compilation import _FeedbackInputWord
from ..optimization.ordering_barrier import is_ordering_barrier
from .routing_cost import _source_routing_counts, _TopologyCostModel
from .routing_emission import _remap_instruction, _routing_metadata, _swap_instruction
from .sabre import _planning_coupling
from .upstream_sabre import _PreparedSabre, _upstream_sabre_target

_Predicate = tuple[tuple[tuple[int, bool], ...], ...]
_Step = tuple[int | None, list[int]]
_NativePredicate = list[list[tuple[int, bool]]]
_InlineEffects = {"measure", "reset", "classical_xor"}
_GuardFields = {
    "conditions",
    "condition_clauses",
    "is_dynamic",
    "routing_branch_anchor",
}


class _PreparedFeedbackSabre(_PreparedSabre, Protocol):
    def route_feedback_word(
        self, classical_width: int, word: _FeedbackInputWord, seed: int
    ) -> tuple[list[tuple[_NativePredicate | None, list[_Step]]], list[int]]: ...


def _operand_proxy(op: Instruction) -> Instruction | None:
    if op.name in _InlineEffects:
        return op
    schema = get_operator_schema(op.name)
    if (
        schema is None
        or not schema.unitary
        or len(op.wires) not in (1, 2)
        or op.metadata.get("is_channel")
        or op.metadata.get("guarded_effect")
        or is_ordering_barrier(op)
    ):
        return None
    return Instruction(
        "i" if len(op.wires) == 1 else "cx",
        op.wires,
        metadata={
            key: value for key, value in op.metadata.items() if key in _GuardFields
        },
    )


def _predicate(op: Instruction) -> _Predicate:
    return tuple(
        tuple((bit, bool(value)) for bit, value in clause)
        for clause in instruction_condition_clauses(op)
    )


def _try_route_upstream_feedback(
    ir: CircuitIR,
    topology: _TopologyCostModel,
    *,
    path_cache_before: dict[str, int],
) -> CircuitIR | None:
    """Route feedback on an unweighted weak graph and restore every branch join."""
    if topology.is_ordered or topology.link_error_rates is not None:
        return None
    if not any(
        op.name == "classical_xor" or (op.metadata and _predicate(op))
        for op in ir.instructions
    ):
        return None
    proxies = []
    for op in ir.instructions:
        proxy = _operand_proxy(op)
        if proxy is None:
            return None
        proxies.append(proxy)
    classical_width = validate_classical_control(ir.instructions, n_qubits=ir.n_wires)
    coupling = _planning_coupling(topology.weak_coupling, ir.n_wires)
    if not coupling.edges:
        return None
    try:
        target = cast(_PreparedFeedbackSabre | None, _upstream_sabre_target(coupling))
    except ImportError:
        return None
    if target is None:
        return None
    word = _encode_feedback(
        replace(ir, instructions=tuple(proxies), measurements=(), observables=()),
        preserve_branch_anchors=True,
    )
    groups, final_layout = target.route_feedback_word(classical_width, word, 19)
    identity = tuple(range(ir.n_wires))
    physical = list(identity)
    routed: list[Instruction] = []
    seen: set[int] = set()
    forward: list[tuple[int, int, int]] = []
    pending: list[tuple[int, int]] = []
    branch_swaps = 0

    def apply_swap(placement: list[int], first: int, second: int) -> None:
        if not coupling.has_edge(first, second):
            raise RuntimeError("feedback SABRE emitted a SWAP outside the topology")
        left, right = placement.index(first), placement.index(second)
        placement[left], placement[right] = second, first

    for raw_guard, steps in groups:
        guard: _Predicate = tuple(
            tuple(map(tuple, clause)) for clause in raw_guard or ()
        )
        if not guard and len(steps) == 1 and steps[0][0] is None:
            left, right = steps[0][1]
            apply_swap(physical, left, right)
            pending.append((left, right))
            continue
        sources = [index for index, _ in steps if index is not None]
        if not sources:
            raise RuntimeError("feedback SABRE emitted a branch without a source")
        anchor = min(sources)
        for left, right in pending:
            routed.append(
                _swap_instruction(
                    left,
                    right,
                    ir.instructions[anchor],
                    strategy="sabre",
                    phase="forward",
                    source_instruction_index=anchor,
                )
            )
            forward.append((left, right, anchor))
        pending.clear()
        placement = physical.copy() if guard else physical
        remaining = iter(sources)
        next_source = next(remaining, None)
        previous_source = anchor
        for index, wires in steps:
            if index is None:
                if not guard:
                    raise RuntimeError("unexpected unguarded SWAP in feedback block")
                left, right = wires
                apply_swap(placement, left, right)
                origin = previous_source if next_source is None else next_source
                source = ir.instructions[origin]
                emitted = _swap_instruction(
                    left,
                    right,
                    source,
                    strategy="sabre",
                    source_instruction_index=origin,
                    phase="branch_restore" if next_source is None else "branch_forward",
                )
                metadata = {
                    key: source.metadata[key]
                    for key in ("conditions", "condition_clauses", "is_dynamic")
                    if key in source.metadata
                }
                emitted = replace(emitted, metadata={**emitted.metadata, **metadata})
                branch_swaps += 1
            else:
                source = ir.instructions[index]
                if index in seen or _predicate(source) != guard:
                    raise RuntimeError(
                        "feedback SABRE changed the source predicate or identity"
                    )
                seen.add(index)
                expected = tuple(placement[wire] for wire in source.wires)
                if tuple(wires) != expected or (
                    len(wires) == 2 and not coupling.has_edge(*wires)
                ):
                    raise RuntimeError("feedback SABRE changed a source placement")
                previous_source = index
                next_source = next(remaining, None)
                if source.name == "classical_xor":
                    # Core validates this instruction's metadata exactly.
                    routed.append(source)
                    continue
                emitted = _remap_instruction(
                    source, expected, strategy="sabre", source_instruction_index=index
                )
            if guard:
                emitted = replace(
                    emitted,
                    metadata={**emitted.metadata, "routing_branch_anchor": anchor},
                )
            routed.append(emitted)
        if guard and placement != physical:
            raise RuntimeError("feedback SABRE failed to restore its branch layout")

    if pending or len(seen) != len(ir.instructions) or physical != final_layout:
        raise RuntimeError("feedback SABRE changed the source count or final layout")
    restore = tuple(reversed(forward))
    if len(restore) > 1:
        shorter = target.restore_static_layout(tuple(final_layout), len(restore))
        if shorter is not None:
            restore = tuple((left, right, forward[0][2]) for left, right in shorter)
    for left, right, index in restore:
        apply_swap(physical, left, right)
        routed.append(
            _swap_instruction(
                left,
                right,
                ir.instructions[index],
                strategy="sabre",
                phase="final_restore",
                source_instruction_index=index,
            )
        )
    if tuple(physical) != identity:
        raise RuntimeError("feedback SABRE failed to restore the logical output order")
    validate_classical_control(routed, n_qubits=ir.n_wires)
    total, forced, skipped = _source_routing_counts(ir, topology)
    metadata = _routing_metadata(
        ir=ir,
        topology=topology,
        strategy="sabre",
        topology_gate_count=total,
        routed_gate_count=forced,
        skipped_channel_count=skipped,
        inserted_swap_count=len(forward) + branch_swaps + len(restore),
        direction_swap_count=0,
        expected_link_faults=None,
        initial_layout=identity,
        pre_restore_layout=tuple(final_layout),
        path_cache_before=path_cache_before,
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
