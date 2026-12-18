"""Optimize logical and placed instructions for a caller-supplied topology."""

from collections import defaultdict, deque
from dataclasses import replace
from itertools import groupby

from ...core.classical.dataflow import ClassicalXor, parse_classical_xor
from ...core.ir.circuit import CircuitIR, Instruction
from ...core.operators.schema import get_operator_schema
from ..lowering.operand_semantics import _operand_symmetry
from ..topology.coupling import CouplingMap
from ..topology.directed_topology import DirectedCouplingMap
from ..topology.link_error_rates import LinkErrorRates
from ..topology.routing_cost import _topology_cost_model, emitted_link_faults
from .canonicalization import _WireLocalProgram
from .upstream_targetless import _optimized_instructions

_PLACEMENT_FIELDS = {
    "layout_mapped",
    "logical_wires",
    "routing_strategy",
    "source_instruction_index",
}
_GUARD_FIELDS = {
    "conditions",
    "condition_clauses",
    "is_dynamic",
    "routing_branch_anchor",
}


def _has_unknown_order(op: Instruction) -> bool:
    return len(op.wires) == 2 and _operand_symmetry(op) is None


def _logical_instructions(program: CircuitIR, level: int) -> tuple[Instruction, ...]:
    # A bare coupling graph has no entangling basis. Keep explicit two-qubit
    # operations visible to the router and later device translation.
    optimized = _optimized_instructions(program, level, synthesize_two_qubit=False)
    return _restore_writes(program, optimized)


def _restore_writes(
    program: CircuitIR, optimized: tuple[Instruction, ...]
) -> tuple[Instruction, ...]:
    if optimized is program.instructions:
        return optimized

    # Routing carries unchanged classical writes through by reference. Restore
    # those writes after the native dataflow pass decodes its instruction word.
    writes: dict[
        tuple[ClassicalXor, tuple[tuple[int, int], ...] | None], deque[Instruction]
    ]
    writes = defaultdict(deque)
    for op in program.instructions:
        if op.name == "classical_xor":
            key = (parse_classical_xor(op), op.metadata.get("conditions"))
            writes[key].append(op)
    if not writes:
        return optimized
    instructions = []
    for op in optimized:
        if op.name == "classical_xor":
            key = (parse_classical_xor(op), op.metadata.get("conditions"))
            originals = writes.get(key)
            if originals and originals[0] == op:
                op = originals.popleft()
        instructions.append(op)
    return tuple(instructions)


def _region_guard(op: Instruction) -> dict[str, object] | None:
    """Identify unitary regions with one guard and no external annotations."""
    if (
        len(op.wires) not in (1, 2)
        or op.name == "swap"
        or op.metadata.keys() - _PLACEMENT_FIELDS - _GUARD_FIELDS
    ):
        return None
    schema = get_operator_schema(op.name)
    if op.matrix is None and (schema is None or not schema.unitary):
        return None
    return {key: value for key, value in op.metadata.items() if key in _GUARD_FIELDS}


def _unconditional_routing_swap(op: Instruction) -> bool:
    return (
        op.name == "swap"
        and op.metadata.get("routing_phase") is not None
        and not (op.metadata.keys() & _GUARD_FIELDS)
    )


def _cancel_routing_swaps(instructions: list[Instruction]) -> tuple[Instruction, ...]:
    """Drop routing SWAPs that are adjacent on their physical qubits."""
    result: list[Instruction] = []
    active = _WireLocalProgram()
    for op in instructions:
        if _unconditional_routing_swap(op):
            position = active.last_touching(op.wires)
            if position is not None:
                previous = active[position]
                if _unconditional_routing_swap(previous) and set(previous.wires) == set(
                    op.wires
                ):
                    active.pop(position)
                    continue
        elif _region_guard(op) is None or op.metadata.keys() & _GUARD_FIELDS:
            result.extend(active)
            active = _WireLocalProgram()
        active.append(op)
    result.extend(active)
    return tuple(result)


def _physical_instructions(
    program: CircuitIR,
    level: int,
    *,
    coupling: CouplingMap | DirectedCouplingMap | LinkErrorRates,
) -> tuple[Instruction, ...]:
    if level == 0:
        return program.instructions
    topology = _topology_cost_model(coupling, program.n_wires, "compile")
    result: list[Instruction] = []
    for guard, region in groupby(program.instructions, key=_region_guard):
        original = tuple(region)
        if guard is None or len(original) < 2:
            result.extend(original)
            continue
        # A measurement, classical write, barrier or SWAP ends a region. A
        # common predicate therefore gates the whole rewrite.
        word = tuple(replace(op, metadata={}) for op in original)
        optimized = _optimized_instructions(
            replace(program, instructions=word), level, synthesize_two_qubit=False
        )
        placed_pairs = tuple(op for op in optimized if len(op.wires) == 2)
        original_pairs = sum(len(op.wires) == 2 for op in original)
        if (
            len(optimized) > len(original)
            or len(placed_pairs) > original_pairs
            or (len(optimized) == len(original) and len(placed_pairs) == original_pairs)
            or any(
                (topology.is_ordered and _has_unknown_order(op))
                or not topology.executes(op, op.wires)
                for op in placed_pairs
            )
            or (emitted_link_faults(placed_pairs, topology) or 0.0)
            > (emitted_link_faults(original, topology) or 0.0)
        ):
            result.extend(original)
            continue
        # A synthesized gate may have several sources. Carry the predicate
        # without inventing a source instruction index or changing the layout.
        result.extend(replace(op, metadata=guard) if guard else op for op in optimized)
    return _cancel_routing_swaps(result)
