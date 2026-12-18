"""Optimize runs under one unchanged predicate without crossing classical writes."""

from dataclasses import replace
from itertools import groupby

from ...core.classical.control import (
    instruction_condition_clauses,
    validate_classical_control,
)
from ...core.ir.circuit import CircuitIR, Instruction
from ...errors import ValidationError
from ..artifacts.upstream_feedback_compilation import _is_measurement_marker
from ..topology._pipeline_selection import _has_rust_compiler
from .canonicalization import merge_self_inverse
from .diagonal_before_measure import remove_diagonal_gates_before_measure
from .inverse_cancellation import merge_inverse_pairs
from .pipeline import _optimize_to_fixed_point

_GUARD = {"is_dynamic", "conditions", "condition_clauses", "routing_branch_anchor"}


def _region(op: Instruction) -> object:
    if op.name in {
        "measure",
        "reset",
        "classical_xor",
        "barrier",
    } or op.metadata.keys() - _GUARD - {
        "layout_mapped",
        "logical_wires",
        "routing_strategy",
        "source_instruction_index",
        "routed",
    }:
        return None
    return instruction_condition_clauses(op), op.metadata.get("routing_branch_anchor")


def optimize_regions(
    source: CircuitIR, level: int, *, allow_fragments: bool = False
) -> tuple[Instruction, ...]:
    """Keep measurements, assignments and routing evidence in the original order."""
    try:
        width = validate_classical_control(
            (op for op in source if not _is_measurement_marker(op)),
            n_qubits=source.n_wires,
        )
    except ValidationError:
        # Standalone optimization can receive a fragment whose predicates
        # depend on an enclosing program. Never lower it as executable feedback.
        if not allow_fragments or not any(
            op.metadata.get("conditions") or op.metadata.get("condition_clauses")
            for op in source
        ):
            raise
        return _optimize_to_fixed_point(source, level).instructions
    # Keep trainable angles and opaque matrices on the Python side. Only
    # immutable scalar operands and classical state cross the Rust boundary.
    if (
        "routing" not in source.metadata
        and _has_rust_compiler()
        and any(
            op.name == "classical_xor"
            or op.name in {"csx", "csxdg", "iswap", "iswapdg"}
            for op in source
        )
        and all(
            op.matrix is None
            and not op.metadata.keys() - _GUARD - {"classical_bit", "guarded_effect"}
            for op in source
        )
    ):
        from .._rust import simplify_feedback
        from ..artifacts.upstream_feedback_compilation import (
            _decode_feedback,
            _encode_feedback,
        )

        deferred: list[object] = []
        passthrough: list[Instruction] = []

        def remember(value: object) -> int:
            deferred.append(value)
            return len(deferred) - 1

        encoded = _encode_feedback(
            replace(source, measurements=(), observables=()),
            remember_angle=remember,
            preserve_branch_anchors=True,
            passthrough=passthrough,
        )
        simplified = simplify_feedback(encoded, width, level >= 2)
        if simplified != encoded:
            decoded = _decode_feedback(
                simplified, None, deferred_angles=deferred, passthrough=passthrough
            )
            if (
                validate_classical_control(
                    (op for op in decoded if not _is_measurement_marker(op)),
                    n_qubits=source.n_wires,
                )
                != width
            ):
                raise ValueError(
                    "feedback simplification changed the classical register width"
                )
            from .manual_topology import _restore_writes

            source = replace(source, instructions=_restore_writes(source, decoded))
    output: list[Instruction] = []
    for key, items in groupby(source, key=_region):
        block = tuple(items)
        if key is None:
            output.extend(block)
            continue
        if "routing" in source.metadata:
            # Do not resynthesize across the router's physical SWAP boundaries.
            placed = replace(source, instructions=block)
            output.extend(merge_inverse_pairs(merge_self_inverse(placed)).instructions)
            continue
        guard = dict(block[0].metadata)
        if instruction_condition_clauses(block[0]):
            guard.setdefault("routing_branch_anchor", len(output))
        bare = tuple(replace(op, metadata={}) for op in block)
        optimized = _optimize_to_fixed_point(
            replace(source, instructions=bare, measurements=(), observables=()), level
        )
        output.extend(replace(op, metadata=guard) if guard else op for op in optimized)
    result = replace(source, instructions=tuple(output))
    if level >= 2 and "routing" not in source.metadata:
        result = remove_diagonal_gates_before_measure(result)
    return result.instructions
