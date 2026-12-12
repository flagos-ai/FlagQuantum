"""Deriving the program level's value graph from a public circuit, and back.

`circuit_to_program` is a real lowering. It reads each instruction's opcode
signature, declares one live qubit value per qubit, chains every gate's consumed
value into the successor it defines, and binds every declared parameter to a
`scalar` value defined by a `constant` operation. A measurement additionally
defines one boolean SSA value, reset advances its qubit value, and conditioned
gates read the live measurement values through canonical DNF. The result is a
straight-line single-entry block whose value flow is the circuit's data flow.

`program_to_circuit` is the inverse, and it runs *before* the recorded payload is
restored: the payload is lowered again and its complete canonical function graph
must equal the record's graph. A record whose graph was edited -- a dropped
operation, an operand re-bound to another value, a retyped result, or a changed
condition -- therefore refuses instead of being reported as an exact round trip.
The payload itself is then restored and re-canonicalized, which catches a payload
that decodes but does not re-encode to the recorded form.

The payload is an attestation, not a source. `MULTI_LEVEL_IR_ARCHITECTURE.md`
section 5.5 keeps observables, terminal measurement requests, and request metadata
with the request rather than with the program. Mid-circuit classical-control
metadata is the exception because it is executable semantics and is represented
as typed def-use. The program carries the canonical payload the circuit came from
and states which sections the round trip has to reproduce. A record without one
has nothing to attest against, so it is refused rather than silently
under-restored.
"""

from __future__ import annotations

from math import isfinite
from typing import Any, cast

from flagquantum.core.classical.dataflow import parse_classical_xor
from flagquantum.core.ir.circuit import (
    CircuitIR,
    Instruction,
    IRSerializationError,
    IRValidationError,
    _has_plain_circuit_encoding,
)

from ....errors import ValidationError
from ...classical.control import (
    instruction_condition_clauses,
    validate_classical_control,
)
from ...parameters import Parameter, ParameterExpression
from ..diagnostics import LEVEL_PROGRAM, PUBLIC_LEVEL, LevelDiagnostic, _diagnostic
from .kraus import kraus_error
from .model import (
    CONSTANT_OPCODE,
    INVALID_INPUT,
    SUPPORTED_EXACT,
    UNSUPPORTED_WITH_DIAGNOSTICS,
    BlockRecord,
    ConditionRef,
    FunctionRecord,
    LevelConversion,
    OpcodeSignature,
    Operation,
    ProgramRecord,
    ValueRef,
    opcode_signature,
)
from .scalar import scalar_literal_error
from .verifier import verify_program_record

__all__ = (
    "circuit_to_program",
    "classify_public_circuit",
    "program_to_circuit",
)


class _UnmodelledOpcodeError(Exception):
    """One instruction the program level cannot state, carrying its refusal."""

    def __init__(self, diagnostic: LevelDiagnostic) -> None:
        super().__init__(diagnostic.message)
        self.diagnostic = diagnostic


class _BlockBuilder:
    """Numbers the values one block defines, in definition order."""

    def __init__(self, name: str, arguments: tuple[ValueRef, ...]) -> None:
        self.name = name
        self.arguments = arguments
        self._next = max((value.index for value in arguments), default=-1) + 1

    def define(self, kind: str) -> ValueRef:
        value = ValueRef(self.name, self._next, kind)
        self._next += 1
        return value


def classify_public_circuit(program: Any) -> LevelConversion:
    """Classify one public input against the level boundary.

    Static and supported dynamic `CircuitIR` values enter exactly. Dynamic
    metadata is validated before lowering so measurement results and conditions
    can be represented as typed def-use rather than interpreted heuristically.
    Anything else is invalid input.
    """
    if not isinstance(program, CircuitIR):
        return LevelConversion(
            state=INVALID_INPUT,
            level=PUBLIC_LEVEL,
            diagnostics=(
                _diagnostic(
                    "level.not_circuit_ir",
                    f"expected a CircuitIR, found {type(program).__name__}",
                ),
            ),
        )
    blocker = _classical_lowering_blocker(program)
    if blocker is not None:
        return blocker
    return LevelConversion(
        state=SUPPORTED_EXACT,
        level=PUBLIC_LEVEL,
        canonical_payload=program.to_dict(),
    )


def _classical_lowering_blocker(program: CircuitIR) -> LevelConversion | None:
    try:
        validate_classical_control(
            program.instructions,
            n_qubits=program.n_wires,
        )
    except (TypeError, ValidationError) as exc:
        conditional = any(
            "conditions" in instruction.metadata
            or "condition_clauses" in instruction.metadata
            for instruction in program.instructions
        )
        diagnostic = (
            _diagnostic(
                "level.conditional_instruction",
                f"invalid classical-control metadata: {exc}",
            )
            if conditional
            else _diagnostic(
                "level.dynamic_instruction",
                f"invalid classical-control metadata: {exc}",
            )
        )
        return LevelConversion(
            state=INVALID_INPUT,
            level=PUBLIC_LEVEL,
            diagnostics=(diagnostic,),
        )
    for index, instruction in enumerate(program.instructions):
        if instruction.metadata.get("guarded_effect"):
            return LevelConversion(
                state=UNSUPPORTED_WITH_DIAGNOSTICS,
                level=PUBLIC_LEVEL,
                diagnostics=(
                    _diagnostic(
                        "level.dynamic_instruction",
                        f"instruction {index} requires a conditional effect result merge",
                    ),
                ),
            )
        if instruction.metadata.get("is_dynamic") and instruction.name not in {
            "measure",
            "reset",
            "classical_xor",
        }:
            return LevelConversion(
                state=UNSUPPORTED_WITH_DIAGNOSTICS,
                level=PUBLIC_LEVEL,
                diagnostics=(
                    _diagnostic(
                        "level.dynamic_instruction",
                        f"instruction {index} ({instruction.name!r}) uses the dynamic "
                        "marker outside measurement or reset",
                    ),
                ),
            )
    return None


def _condition_identity(condition: ConditionRef) -> tuple[str, int, bool]:
    return condition.value.scope, condition.value.index, condition.equals


def _lower_conditions(
    instruction: Instruction,
    classical_values: dict[int, ValueRef],
) -> tuple[tuple[ConditionRef, ...], ...]:
    """Map canonical public bit tests to canonical boolean SSA references."""

    clauses = []
    for clause in instruction_condition_clauses(instruction):
        conditions = tuple(
            sorted(
                (
                    ConditionRef(classical_values[bit], bool(expected))
                    for bit, expected in clause
                ),
                key=_condition_identity,
            )
        )
        clauses.append(conditions)
    return tuple(
        sorted(
            clauses,
            key=lambda clause: (
                len(clause),
                tuple(_condition_identity(condition) for condition in clause),
            ),
        )
    )


def _lower_instructions(
    circuit: CircuitIR, *, explicit_returns: bool = False
) -> BlockRecord:
    """Build the entry block whose operations realize `circuit`'s instructions.

    The block declares one live qubit value per qubit, and each instruction
    consumes the value its qubit currently holds and defines that qubit's successor.
    A parameter becomes a `constant` operation defining a `scalar` value that the
    gate operation binds by name, so a parameter is a value with a def-use rather
    than a literal embedded in an operation.

    Raises:
        _UnmodelledOpcodeError: One instruction's opcode has no program-level type
            signature, so the circuit is refused rather than approximated.
    """
    arguments = tuple(
        ValueRef("entry", index, "qubit") for index in range(circuit.n_wires)
    )
    builder = _BlockBuilder("entry", arguments)
    wires = list(arguments)
    classical_values: dict[int, ValueRef] = {}
    operations: list[Operation] = []
    for index, instruction in enumerate(circuit.instructions):
        channel_data = None
        if instruction.name == "kraus":
            matrices = instruction.matrix
            error = None
            if instruction.metadata.get("is_channel") is not True:
                error = "materialized channel requires is_channel=True"
            elif not isinstance(matrices, tuple) or any(
                getattr(matrix, "ndim", None) != 2 for matrix in matrices
            ):
                error = "materialized channel requires a tuple of rank-two tensors"
            else:
                channel_data = tuple(
                    tuple(
                        tuple(complex(value) for value in row)
                        for row in matrix.detach().cpu().tolist()
                    )
                    for matrix in matrices
                )
                error = kraus_error(channel_data, len(instruction.wires))
            if error is not None:
                raise _UnmodelledOpcodeError(
                    _diagnostic("program.matrix_invalid", error)
                )
        if instruction.name == "classical_xor":
            operation = parse_classical_xor(instruction)
            # Read all old definitions before binding the new destination, so
            # overwritten slots and destination aliases have the same semantics.
            sources = tuple(classical_values[bit] for bit in operation.sources)
            value = builder.define("bool")
            operations.append(
                Operation(
                    "bool_one" if operation.constant else "bool_zero", results=(value,)
                )
            )
            for source in sources:
                result = builder.define("bool")
                operations.append(
                    Operation("bool_xor", operands=(value, source), results=(result,))
                )
                value = result
            condition = _lower_conditions(instruction, classical_values)
            if condition:
                result = builder.define("bool")
                operations.append(
                    Operation(
                        "bool_select",
                        operands=(value, classical_values[operation.target]),
                        results=(result,),
                        condition_clauses=condition,
                    )
                )
                value = result
            classical_values[operation.target] = value
            continue
        signature = opcode_signature(instruction.name, arity=len(instruction.wires))
        if signature is None:
            raise _UnmodelledOpcodeError(
                _diagnostic(
                    "program.opcode_unknown",
                    f"instruction {index} ({instruction.name!r}) is outside the program "
                    "level's operator vocabulary, so its operands and results are not "
                    "typed here",
                )
            )
        parameters: list[tuple[str, ValueRef]] = []
        for name in signature.parameters:
            parameter = instruction.params[name]
            literal = (
                parameter
                if isinstance(parameter, (Parameter, ParameterExpression))
                else float(parameter)
            )
            error = scalar_literal_error(literal)
            if error is not None:
                raise _UnmodelledOpcodeError(_diagnostic("program.result_kind", error))
            scalar = builder.define("scalar")
            operations.append(
                Operation(
                    CONSTANT_OPCODE,
                    results=(scalar,),
                    literal=literal,
                )
            )
            parameters.append((name, scalar))
        operands = tuple(wires[wire] for wire in instruction.wires)
        results = tuple(builder.define(kind) for kind in signature.result_kinds)
        qubit_results = results[: len(instruction.wires)]
        for wire, result in zip(instruction.wires, qubit_results, strict=True):
            wires[wire] = result
        if instruction.name == "measure":
            classical_values[int(instruction.metadata["classical_bit"])] = results[-1]
        operations.append(
            Operation(
                instruction.name,
                operands=operands,
                results=results,
                parameters=tuple(parameters),
                matrix=(
                    tuple(
                        tuple(complex(value) for value in row)
                        for row in instruction.matrix.detach().cpu().tolist()
                    )
                    if instruction.matrix is not None and instruction.name != "kraus"
                    else None
                ),
                kraus=channel_data,
                condition_clauses=_lower_conditions(
                    instruction,
                    classical_values,
                ),
            )
        )
    return BlockRecord(
        "entry",
        arguments,
        operations=tuple(operations),
        return_values=tuple(wires) if explicit_returns else None,
    )


def circuit_to_program(program: Any) -> LevelConversion:
    """Lower one public circuit to the program level, exactly or not at all.

    The record states the circuit's control-flow graph, its typed value flow, and
    the canonical payload the lowering is measured against. Nothing about the
    payload is copied into the graph: the graph is derived from the instructions,
    and `program_to_circuit` re-derives the instructions from the graph.
    """
    return _lower_classified_circuit(program, classify_public_circuit(program))


def _lower_classified_circuit(
    program: Any, classification: LevelConversion
) -> LevelConversion:
    if classification.state != SUPPORTED_EXACT:
        return LevelConversion(
            state=classification.state,
            level=LEVEL_PROGRAM,
            diagnostics=classification.diagnostics,
        )
    # `classify_public_circuit` proved this is a `CircuitIR` before it returned an
    # exact classification, so the lowering may read it as one.
    try:
        entry = _lower_instructions(program)
    except _UnmodelledOpcodeError as refusal:
        return LevelConversion(
            state=UNSUPPORTED_WITH_DIAGNOSTICS,
            level=LEVEL_PROGRAM,
            diagnostics=(refusal.diagnostic,),
        )
    record = ProgramRecord(
        functions=(FunctionRecord(name="main", entry=entry.name, blocks=(entry,)),),
        canonical_payload=classification.canonical_payload,
    )
    return LevelConversion(
        state=SUPPORTED_EXACT,
        level=LEVEL_PROGRAM,
        record=record,
        canonical_payload=classification.canonical_payload,
    )


def _same_literal(left: object, right: object) -> bool:
    """Compare only built-in values with no custom equality or conversion."""
    kind = type(left)
    if kind is not type(right):
        return False
    if type(left) is dict and type(right) is dict:
        return (
            all(type(key) is str for key in left)
            and all(type(key) is str for key in right)
            and left.keys() == right.keys()
            and all(_same_literal(value, right[key]) for key, value in left.items())
        )
    if type(left) is tuple and type(right) is tuple:
        return len(left) == len(right) and all(
            _same_literal(a, b) for a, b in zip(left, right, strict=True)
        )
    return (
        left is None or kind is str or kind is bool or kind is int or kind is float
    ) and left == right


def _same_lowering_input(source: CircuitIR, restored: CircuitIR) -> bool:
    if (
        type(source) is not CircuitIR
        or source.n_wires != restored.n_wires
        or len(source.instructions) != len(restored.instructions)
    ):
        return False
    return all(
        type(left) is Instruction
        and left.name == right.name
        and left.wires == right.wires
        and left.matrix is None
        and right.matrix is None
        and _same_literal(left.params, right.params)
        and _same_literal(left.metadata, right.metadata)
        for left, right in zip(source.instructions, restored.instructions, strict=True)
    )


def _restore_exact_lowering_input(
    program: CircuitIR, classification: LevelConversion
) -> CircuitIR | None:
    payload = classification.canonical_payload
    if classification.state != SUPPORTED_EXACT or payload is None:
        return None
    try:
        restored = CircuitIR.from_dict(payload)
    except (
        IRValidationError,
        IRSerializationError,
        AttributeError,
        KeyError,
        TypeError,
    ):
        return None
    if _same_lowering_input(program, restored) and restored.to_dict() == payload:
        return restored
    return None


def _admits_straight_line_circuit(program: CircuitIR) -> bool:
    """Prove that canonical lowering would produce a well-typed single block.

    This check is for local callers that need admission but no graph to hand
    off. Classification checks definition order and canonical classical guards.
    With distinct qubits and matching signatures, lowering consumes each current
    qubit once and gives its successor a fresh value. Measurement and XOR are
    the only producers of the classical slots this lowering can read.
    """
    restored: CircuitIR | None
    if _has_plain_circuit_encoding(program):
        if _classical_lowering_blocker(program) is not None:
            return False
        restored = program
    else:
        restored = _restore_exact_lowering_input(
            program, classify_public_circuit(program)
        )
        if restored is None:
            return False
    signatures: dict[str, OpcodeSignature | None] = {}
    for instruction in restored.instructions:
        name = instruction.name
        if name == "classical_xor":
            # The classifier checks XOR sources and destination before lowering.
            continue
        if name in {"any", "kraus"}:
            return False
        if name not in signatures:
            signatures[name] = opcode_signature(name)
        signature = signatures[name]
        arity = len(instruction.wires)
        qubits = ("qubit",) * arity
        results = (*qubits, "bool") if name == "measure" else qubits
        if (
            signature is None
            or signature.operand_kinds != qubits
            or signature.result_kinds != results
            or len(set(instruction.wires)) != arity
        ):
            return False
        for parameter in signature.parameters:
            literal = instruction.params.get(parameter)
            if type(literal) not in (int, float):
                return False
            try:
                if not isfinite(cast(int | float, literal)):
                    return False
            except OverflowError:
                return False
    return True


def _roundtrip_circuit_program(
    program: CircuitIR,
) -> tuple[LevelConversion, LevelConversion | None]:
    """Verify a local round trip using one typed graph when the codec is exact."""
    classification = classify_public_circuit(program)
    payload = classification.canonical_payload
    restored = _restore_exact_lowering_input(program, classification)
    if restored is not None:
        # Build the graph from the decoded snapshot, even if the caller still
        # owns mutable metadata.
        lowered = _lower_classified_circuit(restored, classification)
        if lowered.record is None:
            return lowered, None
        diagnostics = verify_program_record(lowered.record)
        if diagnostics:
            restored_result = LevelConversion(
                state=INVALID_INPUT,
                level=LEVEL_PROGRAM,
                diagnostics=diagnostics,
            )
        else:
            restored_result = LevelConversion(
                state=SUPPORTED_EXACT,
                level=PUBLIC_LEVEL,
                canonical_payload=payload,
            )
        return lowered, restored_result

    lowered = _lower_classified_circuit(program, classification)
    if lowered.record is None:
        return lowered, None
    return lowered, program_to_circuit(lowered.record)


def program_to_circuit(record: Any) -> LevelConversion:
    """Restore the public circuit a program-level record states.

    The record is verified, the payload is lowered into its canonical function
    graph, and that graph must agree exactly with the record before the payload is
    restored. The restored circuit must then canonicalize to exactly the payload
    the record carried.
    """
    if not isinstance(record, ProgramRecord):
        return LevelConversion(
            state=INVALID_INPUT,
            level=LEVEL_PROGRAM,
            diagnostics=(
                _diagnostic(
                    "level.not_program_record",
                    f"expected a ProgramRecord, found {type(record).__name__}",
                ),
            ),
        )
    diagnostics = verify_program_record(record)
    if diagnostics:
        return LevelConversion(
            state=INVALID_INPUT, level=LEVEL_PROGRAM, diagnostics=diagnostics
        )
    if record.physical_context is not None:
        from .physical import IsingContext

        return LevelConversion(
            state=UNSUPPORTED_WITH_DIAGNOSTICS,
            level=LEVEL_PROGRAM,
            diagnostics=(
                _diagnostic(
                    "level.no_canonical_payload",
                    (
                        "native Ising braids cannot lower to CircuitIR"
                        if isinstance(record.physical_context, IsingContext)
                        else "native Rydberg timelines cannot lower to CircuitIR; use flagquantum.runtime.evolution"
                    ),
                ),
            ),
        )
    if record.canonical_payload is None:
        return LevelConversion(
            state=UNSUPPORTED_WITH_DIAGNOSTICS,
            level=LEVEL_PROGRAM,
            diagnostics=(
                _diagnostic(
                    "level.no_canonical_payload",
                    "this record records no canonical payload, so the public circuit "
                    "cannot be restored from the operation graph alone",
                ),
            ),
        )
    try:
        circuit = CircuitIR.from_dict(record.canonical_payload)
    except (
        IRValidationError,
        IRSerializationError,
        AttributeError,
        KeyError,
        TypeError,
    ) as exc:
        # The recorded payload is untrusted at this point: it may have been
        # edited since it was recorded. The decoder reaches into nested fields,
        # so a malformed one surfaces as an attribute or key error rather than a
        # validation error, and every one of those is a refusal, not a crash.
        return LevelConversion(
            state=INVALID_INPUT,
            level=LEVEL_PROGRAM,
            diagnostics=(
                _diagnostic(
                    "level.payload_invalid",
                    f"the recorded payload is not a readable CircuitIR: {exc}",
                ),
            ),
        )
    classification = classify_public_circuit(circuit)
    try:
        explicit_returns = (
            len(record.functions) == 1
            and len(record.functions[0].blocks) == 1
            and record.functions[0].blocks[0].return_values is not None
        )
        expected_entry = _lower_instructions(circuit, explicit_returns=explicit_returns)
    except (KeyError, _UnmodelledOpcodeError):
        expected_entry = None
    expected_functions = (
        ()
        if expected_entry is None
        else (FunctionRecord(name="main", entry="entry", blocks=(expected_entry,)),)
    )
    if (
        classification.state != SUPPORTED_EXACT
        or expected_entry is None
        or record.functions != expected_functions
    ):
        return LevelConversion(
            state=UNSUPPORTED_WITH_DIAGNOSTICS,
            level=LEVEL_PROGRAM,
            diagnostics=(
                _diagnostic(
                    "level.round_trip_mismatch",
                    "the operation graph does not exactly re-derive the canonical "
                    "instruction payload",
                ),
            ),
        )
    restored = circuit.to_dict()
    if restored != record.canonical_payload:
        return LevelConversion(
            state=UNSUPPORTED_WITH_DIAGNOSTICS,
            level=LEVEL_PROGRAM,
            diagnostics=(
                _diagnostic(
                    "level.round_trip_mismatch",
                    "the recorded payload is not the canonical form: restoring it "
                    "produces a different payload",
                ),
            ),
        )
    return LevelConversion(
        state=SUPPORTED_EXACT, level=PUBLIC_LEVEL, canonical_payload=restored
    )
