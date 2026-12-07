"""Private device text and layout evidence for the upstream feedback compiler."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from datetime import datetime

from ...core.classical.control import validate_classical_control
from ...core.classical.dataflow import ClassicalXor
from ...core.ir.circuit import CircuitIR, Instruction
from ...core.target_capabilities import TargetCapabilitySnapshot
from ..construction.dynamic import measurement_instruction, reset_instruction
from ..topology.coupling import CouplingMap
from ..topology.directed_topology import DirectedCouplingMap
from .artifact_compilation import ArtifactCompilationError
from .target_conformance import (
    TargetConformanceError,
    _matches_native_openqasm3_gate_line,
    _parse_qasm_instruction,
)
from .upstream_feedback_compilation import (
    _BranchTrace,
    _compile_upstream_feedback,
    _UpstreamFeedbackCompilation,
)
from .upstream_static_compilation import (
    _PreparedUpstreamCompiler,
    _upstream_target_basis,
)

_SCHEMA = "flagquantum.experimental.upstream_feedback_device.v1"
_ROUTED_SCHEMA = "flagquantum.experimental.upstream_feedback_device.v2"
_CONDITION = re.compile(r"c\[([0-9]+)\] == (true|false)")
_MEASURE = re.compile(r"c\[([0-9]+)\] = measure q\[([0-9]+)\];")
_RESET = re.compile(r"reset q\[([0-9]+)\];")
_ASSIGN = re.compile(r"c\[([0-9]+)\] = (.+);")
_BIT = re.compile(r"c\[([0-9]+)\]")
_BRANCH = re.compile(r"if \((.+)\) \{(?: (.+) \})?")


@dataclass(frozen=True)
class _UpstreamFeedbackDeviceArtifact:
    openqasm: str
    receipt: str
    identity: str


@dataclass(frozen=True)
class _ValidatedUpstreamFeedbackDevice:
    """In-process evidence for a checked device program and source binding."""

    artifact: _UpstreamFeedbackDeviceArtifact
    replay: _UpstreamFeedbackCompilation
    source_hash: str
    snapshot_id: str
    topology_identity: str
    classical_width: int
    evaluated_at: datetime | None

    def bind(
        self,
        artifact: _UpstreamFeedbackDeviceArtifact,
        source: CircuitIR,
        snapshot: TargetCapabilitySnapshot,
        coupling: CouplingMap | DirectedCouplingMap,
        *,
        evaluated_at: datetime | None = None,
    ) -> None:
        if (
            self.artifact != artifact
            or self.source_hash != source.content_hash
            or self.snapshot_id != snapshot.snapshot_id
            or self.topology_identity != coupling.topology_identity
        ):
            raise ArtifactCompilationError(
                "local feedback conformance binding mismatch"
            )
        if evaluated_at is None or evaluated_at != self.evaluated_at:
            _upstream_target_basis(snapshot, coupling, evaluated_at)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _receipt_text(fields: dict[str, object]) -> str:
    return json.dumps(fields, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _written_slots(instructions: tuple[Instruction, ...]) -> list[int]:
    return sorted(
        {
            op.metadata["classical_bit"]
            for op in instructions
            if op.name in {"measure", "classical_xor"}
        }
    )


def _binding(
    source: CircuitIR,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    classical_width: int,
    openqasm: str,
    schema: str,
) -> dict[str, object]:
    return {
        "schema": schema,
        "preset": "qiskit-2.6.2-level-2",
        "source_hash": source.content_hash,
        "target_snapshot": snapshot.snapshot_id,
        "topology": coupling.topology_identity,
        "physical_width": coupling.n_qubits,
        "logical_width": source.n_wires,
        "classical_width": classical_width,
        "classical_written_slots": _written_slots(source.instructions),
        "initial_state": "zero",
        "openqasm_sha256": _digest(openqasm),
    }


def _compile_feedback_for_device(
    source: CircuitIR,
    compiler: _PreparedUpstreamCompiler,
    seed: int,
    initial_layout: tuple[int, ...] | None,
) -> _UpstreamFeedbackCompilation:
    if initial_layout is None:
        return _compile_upstream_feedback(source, compiler, seed=seed)
    return _compile_upstream_feedback(
        source, compiler, seed=seed, initial_layout=initial_layout
    )


def _compile_upstream_feedback_device(
    source: CircuitIR,
    compiler: _PreparedUpstreamCompiler,
    *,
    seed: int = 19,
    initial_layout: tuple[int, ...] | None = None,
) -> _UpstreamFeedbackDeviceArtifact:
    return _seal_upstream_feedback_device(
        source,
        _compile_feedback_for_device(source, compiler, seed, initial_layout),
        compiler.snapshot,
        compiler.coupling,
        seed=seed,
        evaluated_at=compiler.evaluated_at,
    )


def _compile_validated_upstream_feedback_device(
    source: CircuitIR,
    compiler: _PreparedUpstreamCompiler,
    *,
    seed: int = 19,
    initial_layout: tuple[int, ...] | None = None,
) -> _ValidatedUpstreamFeedbackDevice:
    compiled = _compile_feedback_for_device(source, compiler, seed, initial_layout)
    artifact, parsed, traces, source_hash, classical_width = (
        _encode_verified_feedback_device(
            source,
            compiled,
            compiler.snapshot,
            compiler.coupling,
            seed=seed,
            evaluated_at=compiler.evaluated_at,
        )
    )
    replay = _materialize_feedback_device(
        source,
        compiler.coupling.n_qubits,
        parsed,
        compiled.initial_layout,
        compiled.final_layout,
        traces,
        compiled.requested_initial_layout,
    )
    return _ValidatedUpstreamFeedbackDevice(
        artifact,
        replay,
        source_hash,
        compiler.snapshot.snapshot_id,
        compiler.coupling.topology_identity,
        classical_width,
        compiler.evaluated_at,
    )


def _verify_upstream_feedback_recompilation(
    artifact: _UpstreamFeedbackDeviceArtifact,
    source: CircuitIR,
    compiler: _PreparedUpstreamCompiler,
    *,
    seed: int = 19,
) -> None:
    """Reproduce the device text and branch evidence from a trusted source."""
    try:
        receipt = json.loads(artifact.receipt)
        if not isinstance(receipt, dict):
            raise ValueError("invalid feedback receipt")
        requested = _requested_feedback_layout(
            receipt, source.n_wires, compiler.coupling.n_qubits
        )
    except (TypeError, ValueError) as error:
        raise ArtifactCompilationError(f"invalid feedback receipt: {error}") from error
    if (
        _compile_upstream_feedback_device(
            source, compiler, seed=seed, initial_layout=requested
        )
        != artifact
    ):
        raise ArtifactCompilationError(
            "feedback receipt does not match native recompilation"
        )


def _seal_upstream_feedback_device(
    source: CircuitIR,
    compiled: _UpstreamFeedbackCompilation,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    seed: int,
    evaluated_at: datetime | None = None,
) -> _UpstreamFeedbackDeviceArtifact:
    artifact, _, _, _, _ = _encode_verified_feedback_device(
        source,
        compiled,
        snapshot,
        coupling,
        seed=seed,
        evaluated_at=evaluated_at,
    )
    return artifact


def _encode_verified_feedback_device(
    source: CircuitIR,
    compiled: _UpstreamFeedbackCompilation,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    seed: int,
    evaluated_at: datetime | None,
) -> tuple[
    _UpstreamFeedbackDeviceArtifact,
    tuple[Instruction, ...],
    tuple[_BranchTrace, ...] | None,
    str,
    int,
]:
    from ...runtime.dynamic.dialects.openqasm3 import _dynamic_qasm3_lines

    try:
        _validate_seed(seed)
        physical_width = coupling.n_qubits
        if compiled.program.n_wires != physical_width:
            raise ValueError("compiled feedback width disagrees with the target")
        initial = _layout(compiled.initial_layout, source.n_wires, physical_width)
        final = _layout(compiled.final_layout, source.n_wires, physical_width)
        requested = compiled.requested_initial_layout
        if (
            requested is not None
            and _layout(requested, source.n_wires, physical_width) != initial
        ):
            raise ValueError("feedback does not retain the requested initial layout")
        classical_width = validate_classical_control(
            source.instructions, n_qubits=source.n_wires
        )
        lines = _dynamic_qasm3_lines(
            compiled.program.instructions,
            n_qubits=physical_width,
            classical_width=classical_width,
        )
        lines.insert(4 if classical_width else 3, f"bit[{source.n_wires}] out;")
        lines.extend(
            f"out[{index}] = measure q[{wire}];" for index, wire in enumerate(final)
        )
        openqasm = "\n".join(lines) + "\n"
        parsed = _verified_device_instructions(
            openqasm,
            snapshot,
            coupling,
            classical_width,
            final,
            evaluated_at,
            expected=compiled.program.instructions,
        )
        if not _instructions_match(parsed, compiled.program.instructions):
            raise ValueError("feedback device text changed the compiled instructions")
        traces = (
            _replay_branch_routing(compiled.branch_traces, coupling)
            if compiled.branch_traces is not None
            else None
        )
        binding = _binding(
            source,
            snapshot,
            coupling,
            classical_width=classical_width,
            openqasm=openqasm,
            schema=_SCHEMA if traces is None else _ROUTED_SCHEMA,
        )
        if _written_slots(parsed) != binding["classical_written_slots"]:
            raise ValueError("feedback device changed the defined classical slots")
    except (TypeError, ValueError, OverflowError, TargetConformanceError) as error:
        raise ArtifactCompilationError(
            f"invalid feedback device artifact: {error}"
        ) from error
    receipt = _receipt_text(
        {
            **binding,
            "initial_layout": initial,
            "final_layout": final,
            "seed": seed,
            **({"branch_routing": traces} if traces is not None else {}),
            **(
                {"requested_initial_layout": requested} if requested is not None else {}
            ),
        }
    )
    source_hash = binding["source_hash"]
    assert isinstance(source_hash, str)
    return (
        _UpstreamFeedbackDeviceArtifact(openqasm, receipt, _digest(receipt)),
        parsed,
        traces,
        source_hash,
        classical_width,
    )


def _instructions_match(
    parsed: tuple[Instruction, ...],
    compiled: tuple[Instruction, ...],
) -> bool:
    # Anchors name implementation-specific nodes. Retain the grouping using the
    # index of the first instruction in each physical branch.
    anchors: dict[int, int] = {}
    if len(parsed) != len(compiled):
        return False
    for index, (actual, expected) in enumerate(zip(parsed, compiled, strict=True)):
        anchor = expected.metadata.get("routing_branch_anchor")
        if anchor is None:
            if actual != expected:
                return False
        elif (
            actual.name != expected.name
            or actual.wires != expected.wires
            or actual.params != expected.params
            or actual.matrix is not expected.matrix
            or actual.metadata
            != {
                **expected.metadata,
                "routing_branch_anchor": anchors.setdefault(anchor, index),
            }
        ):
            return False
    return True


def _replay_upstream_feedback_device(
    artifact: _UpstreamFeedbackDeviceArtifact,
    source: CircuitIR,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    evaluated_at: datetime | None = None,
) -> _UpstreamFeedbackCompilation:
    return _validate_replayed_feedback_device(
        artifact,
        source,
        snapshot,
        coupling,
        evaluated_at=evaluated_at,
    ).replay


def _validate_replayed_feedback_device(
    artifact: _UpstreamFeedbackDeviceArtifact,
    source: CircuitIR,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    *,
    evaluated_at: datetime | None = None,
) -> _ValidatedUpstreamFeedbackDevice:
    """Verify bindings and recover the physical program without compiling again.

    The identity binds an already trusted receipt. This check does not establish
    semantic equivalence to the source independently of the compiler.
    """
    if _digest(artifact.receipt) != artifact.identity:
        raise ArtifactCompilationError("feedback receipt identity mismatch")
    try:
        receipt = json.loads(artifact.receipt)
        if not isinstance(receipt, dict) or receipt.get("schema") not in (
            _SCHEMA,
            _ROUTED_SCHEMA,
        ):
            raise ValueError("unsupported feedback receipt schema")
        schema = receipt["schema"]
        trace_fields = {"branch_routing"} if schema == _ROUTED_SCHEMA else set()
        if "requested_initial_layout" in receipt:
            trace_fields.add("requested_initial_layout")
        classical_width = validate_classical_control(
            source.instructions, n_qubits=source.n_wires
        )
        expected = _binding(
            source,
            snapshot,
            coupling,
            classical_width=classical_width,
            openqasm=artifact.openqasm,
            schema=schema,
        )
        if (
            set(receipt)
            != {*expected, *trace_fields, "initial_layout", "final_layout", "seed"}
            or _receipt_text(receipt) != artifact.receipt
            or any(receipt[key] != value for key, value in expected.items())
        ):
            raise ValueError("feedback receipt binding mismatch")
        _validate_seed(receipt["seed"])
        initial = _layout(receipt["initial_layout"], source.n_wires, coupling.n_qubits)
        requested = _requested_feedback_layout(
            receipt, source.n_wires, coupling.n_qubits
        )
        if requested is not None and requested != initial:
            raise ValueError("feedback does not retain the requested initial layout")
        final = _layout(receipt["final_layout"], source.n_wires, coupling.n_qubits)
        traces = (
            _replay_branch_routing(receipt["branch_routing"], coupling)
            if schema == _ROUTED_SCHEMA
            else None
        )
        instructions = _verified_device_instructions(
            artifact.openqasm,
            snapshot,
            coupling,
            classical_width,
            final,
            evaluated_at,
        )
        if _written_slots(instructions) != expected["classical_written_slots"]:
            raise ValueError("feedback device changed the defined classical slots")
    except (TypeError, ValueError, OverflowError, TargetConformanceError) as error:
        raise ArtifactCompilationError(
            f"invalid feedback device artifact: {error}"
        ) from error
    source_hash = expected["source_hash"]
    assert isinstance(source_hash, str)
    replay = _materialize_feedback_device(
        source, coupling.n_qubits, instructions, initial, final, traces, requested
    )
    return _ValidatedUpstreamFeedbackDevice(
        artifact,
        replay,
        source_hash,
        snapshot.snapshot_id,
        coupling.topology_identity,
        classical_width,
        evaluated_at,
    )


def _materialize_feedback_device(
    source: CircuitIR,
    physical_width: int,
    instructions: tuple[Instruction, ...],
    initial: tuple[int, ...],
    final: tuple[int, ...],
    traces: tuple[_BranchTrace, ...] | None,
    requested: tuple[int, ...] | None = None,
) -> _UpstreamFeedbackCompilation:
    program = replace(
        source,
        n_wires=physical_width,
        shape=(
            source.shape if source.n_wires == physical_width else (2**physical_width,)
        ),
        instructions=instructions,
    )
    return _UpstreamFeedbackCompilation(program, initial, final, traces, requested)


def _validate_seed(seed: object) -> None:
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("invalid feedback seed")


def _layout(slots: object, logical: int, physical: int) -> tuple[int, ...]:
    if (
        not isinstance(slots, (list, tuple))
        or len(slots) != logical
        or any(type(slot) is not int or not 0 <= slot < physical for slot in slots)
        or len(set(slots)) != logical
    ):
        raise ValueError("invalid feedback layout")
    return tuple(slots)


def _requested_feedback_layout(
    receipt: dict[str, object], logical_width: int, physical_width: int
) -> tuple[int, ...] | None:
    if "requested_initial_layout" not in receipt:
        return None
    return _layout(receipt["requested_initial_layout"], logical_width, physical_width)


def _verified_device_instructions(
    text: str,
    snapshot: TargetCapabilitySnapshot,
    coupling: CouplingMap | DirectedCouplingMap,
    classical_width: int,
    final: tuple[int, ...],
    evaluated_at: datetime | None,
    *,
    expected: tuple[Instruction, ...] = (),
) -> tuple[Instruction, ...]:
    basis = _upstream_target_basis(snapshot, coupling, evaluated_at)
    return _parse_device_text(
        text, coupling, frozenset(basis), classical_width, final, expected
    )


def _replay_branch_routing(
    records: object,
    coupling: CouplingMap | DirectedCouplingMap,
) -> tuple[_BranchTrace, ...]:
    if not isinstance(records, (list, tuple)):
        raise ValueError("invalid feedback branch routing records")
    verified: dict[tuple[tuple[int, int], ...], tuple[int, ...]] = {}
    traces = []
    edges = set(coupling.edges)
    for record in records:
        if not isinstance(record, (list, tuple)) or len(record) != 3:
            raise ValueError("invalid feedback branch routing record")
        raw_path, raw_slots, raw_swaps = record
        path, swaps = _integer_pairs(raw_path), _integer_pairs(raw_swaps)
        if (
            not path
            or path in verified
            or (len(path) > 1 and path[:-1] not in verified)
            or not isinstance(raw_slots, (list, tuple))
            or any(
                type(slot) is not int or not 0 <= slot < coupling.n_qubits
                for slot in raw_slots
            )
            or len(set(raw_slots)) != len(raw_slots)
        ):
            raise ValueError("invalid feedback branch layout or path")
        slots = tuple(raw_slots)
        if len(path) > 1 and not set(slots).issubset(verified[path[:-1]]):
            raise ValueError("feedback branch uses slots outside its caller")
        if swaps:
            permutation = {slot: slot for slot in slots}
            for left, right in swaps:
                if (
                    left == right
                    or left not in permutation
                    or right not in permutation
                    or ((left, right) not in edges and (right, left) not in edges)
                ):
                    raise ValueError("invalid feedback branch routing SWAP")
                permutation[left], permutation[right] = (
                    permutation[right],
                    permutation[left],
                )
            if any(slot != origin for slot, origin in permutation.items()):
                raise ValueError("feedback branch does not restore its caller's layout")
        verified[path] = slots
        traces.append((path, slots, swaps))
    return tuple(traces)


def _integer_pairs(value: object) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(pair, (list, tuple))
        or len(pair) != 2
        or any(type(item) is not int or item < 0 for item in pair)
        for pair in value
    ):
        raise ValueError("invalid feedback branch routing indices")
    return tuple((pair[0], pair[1]) for pair in value)


def _parse_device_text(
    text: str,
    coupling: CouplingMap | DirectedCouplingMap,
    basis: frozenset[str],
    classical_width: int,
    final_layout: tuple[int, ...],
    expected: tuple[Instruction, ...] = (),
) -> tuple[Instruction, ...]:
    lines = text.splitlines()
    header = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        f"qubit[{coupling.n_qubits}] q;",
        *([f"bit[{classical_width}] c;"] if classical_width else []),
        f"bit[{len(final_layout)}] out;",
    ]
    terminal = [
        f"out[{index}] = measure q[{wire}];" for index, wire in enumerate(final_layout)
    ]
    if len(lines) < len(header) + len(terminal) or lines[: len(header)] != header:
        raise ValueError("invalid feedback device register declarations")
    if lines[-len(terminal) :] != terminal:
        raise ValueError(
            "feedback terminal measurements do not match the logical layout"
        )
    instructions: list[Instruction] = []
    guard: dict[str, object] | None = None
    anchor = 0
    for line in lines[len(header) : -len(terminal)]:
        if guard is not None:
            if line == "}" and len(instructions) > anchor:
                guard = None
            elif line.startswith("  "):
                instructions.append(
                    _parse_qasm_instruction(
                        line[2:],
                        n_wires=coupling.n_qubits,
                        index=len(instructions),
                        metadata=guard,
                    )
                )
            else:
                raise ValueError("invalid feedback branch body")
        elif match := _BRANCH.fullmatch(line):
            condition = _parse_condition(match[1])
            if match[2] is None:
                anchor = len(instructions)
                guard = {**condition, "routing_branch_anchor": anchor}
            else:
                op = _parse_statement(match[2], coupling.n_qubits, len(instructions))
                if op.name != "classical_xor":
                    raise ValueError("unsupported inline feedback branch")
                instructions.append(replace(op, metadata={**op.metadata, **condition}))
        else:
            index = len(instructions)
            if index < len(expected):
                known = expected[index]
                if _matches_native_openqasm3_gate_line(line, known, coupling.n_qubits):
                    # The recognized spelling round-trips exact finite float
                    # literals. The device basis and control checks still run.
                    instructions.append(known)
                    continue
            instructions.append(_parse_statement(line, coupling.n_qubits, index))
    if guard is not None:
        raise ValueError("unclosed feedback branch")
    edges = set(coupling.edges)
    if isinstance(coupling, CouplingMap):
        edges.update((right, left) for left, right in coupling.edges)
    for op in instructions:
        if op.name in {"measure", "reset", "classical_xor"}:
            continue
        arity = 2 if op.name in {"cx", "cz"} else 1
        if (
            op.name not in basis
            or len(op.wires) != arity
            or (arity == 2 and op.wires not in edges)
        ):
            raise ValueError(
                "feedback device gate is outside the target basis or coupling"
            )
    if (
        validate_classical_control(instructions, n_qubits=coupling.n_qubits)
        != classical_width
    ):
        raise ValueError("feedback device changed classical width")
    return tuple(instructions)


def _parse_condition(expression: str) -> dict[str, object]:
    parts = expression.split(" || ")
    clauses = []
    for part in parts:
        if len(parts) > 1:
            if not (part.startswith("(") and part.endswith(")")):
                raise ValueError("invalid feedback disjunction")
            part = part[1:-1]
        clause = []
        for term in part.split(" && "):
            match = _CONDITION.fullmatch(term)
            if match is None:
                raise ValueError("invalid feedback predicate")
            clause.append((int(match[1]), int(match[2] == "true")))
        clauses.append(tuple(clause))
    return (
        {"conditions": clauses[0]}
        if len(clauses) == 1
        else {"condition_clauses": tuple(clauses)}
    )


def _parse_statement(line: str, width: int, index: int) -> Instruction:
    if match := _MEASURE.fullmatch(line):
        return measurement_instruction(int(match[2]), classical_bit=int(match[1]))
    if match := _RESET.fullmatch(line):
        return reset_instruction(int(match[1]))
    if match := _ASSIGN.fullmatch(line):
        terms = match[2].split(" ^ ")
        constant = terms[-1] == "true"
        if constant or terms == ["false"]:
            terms.pop()
        sources = []
        for term in terms:
            bit = _BIT.fullmatch(term)
            if bit is None:
                raise ValueError("invalid feedback XOR operand")
            sources.append(int(bit[1]))
        return ClassicalXor(tuple(sources), int(match[1]), constant).instruction()
    return _parse_qasm_instruction(line, n_wires=width, index=index)
