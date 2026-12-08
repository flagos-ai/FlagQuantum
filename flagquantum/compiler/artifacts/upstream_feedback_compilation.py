"""Translate CircuitIR feedback into the upstream native preset."""

from collections.abc import Callable, Sequence
from dataclasses import replace

from ...core.artifacts._feedback import (
    _BranchTrace as _BranchTrace,
)
from ...core.artifacts._feedback import (
    _UpstreamFeedbackCompilation as _UpstreamFeedbackCompilation,
)
from ...core.classical.control import (
    CLASSICAL_CONTROL_KEYS,
    instruction_condition_clauses,
    validate_classical_control,
)
from ...core.classical.dataflow import ClassicalXor, parse_classical_xor
from ...core.ir.circuit import CircuitIR, Instruction
from ...core.operators.schema import get_operator_schema
from ..construction.dynamic import (
    conditional_instruction,
    measurement_instruction,
    reset_instruction,
)
from ..optimization.ordering_barrier import is_ordering_barrier
from .artifact_compilation import ArtifactCompilationError
from .upstream_static_compilation import (
    _FeedbackAngle,
    _FeedbackInputOperation,
    _FeedbackInputWord,
    _FeedbackWord,
    _PreparedNativeTopology,
    _upstream_gate_operands,
    _upstream_matrix_values,
)


def _is_measurement_marker(instruction: Instruction) -> bool:
    """Identify an opaque inline measurement with no classical destination."""
    return (
        instruction.name == "measure"
        and instruction.metadata.get("is_dynamic") is True
        and "guarded_effect" not in instruction.metadata
        and not any(
            key in instruction.metadata
            for key in CLASSICAL_CONTROL_KEYS
            if key != "is_dynamic"
        )
    )


def _encode_feedback(
    source: CircuitIR,
    *,
    remember_angle: Callable[[object], int] | None = None,
    scalar_angle: Callable[[object], float | None] | None = None,
    preserve_branch_anchors: bool = False,
    passthrough: list[Instruction] | None = None,
) -> _FeedbackInputWord:
    if source.measurements or source.observables:
        raise ArtifactCompilationError(
            "feedback compilation requires inline measurements"
        )
    word: _FeedbackInputWord = []
    previous_gate = False
    previous_anchor = None
    for instruction in source:
        clauses = instruction_condition_clauses(instruction)
        guard = (
            tuple(
                tuple((bit, bool(value)) for bit, value in clause) for clause in clauses
            )
            or None
        )
        if (
            passthrough is not None
            and guard is None
            and (
                is_ordering_barrier(instruction) or _is_measurement_marker(instruction)
            )
        ):
            word.append((None, [(len(passthrough),)]))
            passthrough.append(instruction)
            previous_gate = False
            continue
        if instruction.name == "classical_xor":
            assignment = parse_classical_xor(instruction)
            # A write can change the predicate for the very next instruction.
            word.append(
                (guard, [(assignment.sources, assignment.target, assignment.constant)])
            )
            previous_gate = False
            continue
        anchor = None
        if instruction.name in {"measure", "reset"}:
            allowed = (
                {"is_dynamic", "classical_bit"}
                if instruction.name == "measure"
                else {"is_dynamic"}
            )
            if instruction.metadata.get("guarded_effect") is True:
                allowed.update(("conditions", "guarded_effect"))
            if (
                set(instruction.metadata) - allowed
                or instruction.params
                or instruction.matrix is not None
            ):
                raise ArtifactCompilationError(
                    "unsupported metadata on measurement or reset"
                )
            bit = instruction.metadata.get("classical_bit")
            operation: _FeedbackInputOperation = (
                (instruction.name, instruction.wires, ()),
                bit,
            )
            if guard is not None:
                # An effect can change the predicate for the next instruction.
                word.append((guard, [operation]))
                previous_gate = False
                continue
        else:
            allowed = {"is_dynamic", "conditions", "condition_clauses"}
            if preserve_branch_anchors and guard is not None:
                allowed.add("routing_branch_anchor")
                if "routing_branch_anchor" in instruction.metadata:
                    anchor = instruction.metadata["routing_branch_anchor"]
                    if type(anchor) is not int or anchor < 0:
                        raise ArtifactCompilationError("invalid feedback branch anchor")
            if instruction.metadata.keys() - allowed:
                raise ArtifactCompilationError(
                    "unsupported instruction metadata in feedback circuit"
                )
            if instruction.matrix is not None:
                operation = (instruction.wires, _upstream_matrix_values(instruction))
            else:
                operation = (
                    _upstream_gate_operands(instruction, remember_angle, scalar_angle),
                    None,
                )
        if previous_gate and word[-1][0] == guard and previous_anchor == anchor:
            word[-1][1].append(operation)
        else:
            word.append((guard, [operation]))
        previous_gate = True
        previous_anchor = anchor
    return word


def _decode_feedback(
    word: _FeedbackWord,
    compiler: _PreparedNativeTopology | None,
    *,
    active_slots: tuple[int, ...] | None = None,
    deferred_angles: Sequence[object] | None = None,
    passthrough: Sequence[Instruction] = (),
) -> tuple[Instruction, ...]:
    instructions = []
    next_passthrough = 0
    for anchor, (guard, operations) in enumerate(word):
        predicate = tuple(
            {bit: int(value) for bit, value in clause} for clause in guard or ()
        )
        for operation in operations:
            if len(operation) == 1:
                if (
                    guard is not None
                    or operation[0] != next_passthrough
                    or next_passthrough >= len(passthrough)
                ):
                    raise ArtifactCompilationError(
                        "compiled feedback changed passthrough order"
                    )
                instructions.append(passthrough[next_passthrough])
                next_passthrough += 1
                continue
            if len(operation) == 3:
                sources, target, constant = operation
                instruction = ClassicalXor(
                    tuple(sources), target, constant
                ).instruction()
                if guard is not None:
                    if len(operations) != 1 or len(predicate) != 1:
                        raise ArtifactCompilationError(
                            "unsupported compiled guarded assignment"
                        )
                    instruction = replace(
                        instruction,
                        metadata={
                            **instruction.metadata,
                            "conditions": tuple(sorted(predicate[0].items())),
                        },
                    )
                instructions.append(instruction)
                continue
            angles: tuple[_FeedbackAngle, ...]
            matrix = None
            if isinstance(operation[1], list):
                if compiler is not None:
                    raise ArtifactCompilationError(
                        "upstream feedback emitted a matrix on a device target"
                    )
                import torch

                wires, rows = operation
                opcode = "unitary"
                bit = None
                angles = ()
                matrix = torch.tensor(rows, dtype=torch.complex128)
            else:
                (opcode, wires, angles), bit = operation
            if active_slots is not None:
                wires = tuple(active_slots[wire] for wire in wires)
            if opcode in {"measure", "reset"} and guard is not None:
                if (
                    len(operations) != 1
                    or len(predicate) != 1
                    or len(wires) != 1
                    or angles
                    or (bit is not None) != (opcode == "measure")
                ):
                    raise ArtifactCompilationError("invalid compiled guarded effect")
                effect_metadata: dict[str, object] = {
                    "is_dynamic": True,
                    "guarded_effect": True,
                    "conditions": tuple(sorted(predicate[0].items())),
                }
                if bit is not None:
                    effect_metadata["classical_bit"] = bit
                instruction = Instruction(
                    opcode, tuple(wires), metadata=effect_metadata
                )
            elif (
                opcode == "measure"
                and guard is None
                and bit is not None
                and len(wires) == 1
            ):
                instruction = measurement_instruction(wires[0], classical_bit=bit)
            elif (
                opcode == "reset" and guard is None and bit is None and len(wires) == 1
            ):
                instruction = reset_instruction(wires[0])
            else:
                params: dict[str, object]
                if compiler is not None:
                    if (
                        opcode not in compiler.basis
                        or bit is not None
                        or len(angles) != int(opcode in {"rx", "rz"})
                        or any(isinstance(angle, tuple) for angle in angles)
                        or len(wires) != (2 if opcode in {"cx", "cz"} else 1)
                        or (len(wires) == 2 and not compiler.coupling.has_edge(*wires))
                    ):
                        raise ArtifactCompilationError(
                            "upstream feedback emitted an illegal device gate"
                        )
                    params = {"theta": angles[0]} if angles else {}
                elif matrix is not None:
                    params = {}
                else:
                    schema = get_operator_schema("cphase" if opcode == "cp" else opcode)
                    if (
                        schema is None
                        or not schema.unitary
                        or bit is not None
                        or len(wires) != schema.arity
                        or len(angles) != len(schema.parameters)
                    ):
                        raise ArtifactCompilationError(
                            "upstream feedback emitted an invalid logical gate"
                        )
                    opcode = schema.opcode
                    params = {}
                    for name, angle in zip(schema.parameters, angles, strict=True):
                        if isinstance(angle, tuple):
                            if deferred_angles is None:
                                raise ArtifactCompilationError(
                                    "unexpected deferred angle in feedback output"
                                )
                            (slot,) = angle
                            params[name] = deferred_angles[slot]
                        else:
                            params[name] = angle
                if guard is None:
                    instruction = Instruction(
                        opcode, tuple(wires), params=params, matrix=matrix
                    )
                else:
                    instruction = conditional_instruction(
                        opcode,
                        tuple(wires),
                        params=params,
                        matrix=matrix,
                        conditions=predicate[0] if len(predicate) == 1 else None,
                        any_of=predicate if len(predicate) > 1 else None,
                    )
                    instruction = replace(
                        instruction,
                        metadata={
                            **instruction.metadata,
                            "routing_branch_anchor": anchor,
                        },
                    )
            instructions.append(instruction)
    if next_passthrough != len(passthrough):
        raise ArtifactCompilationError(
            "compiled feedback omitted a passthrough instruction"
        )
    return tuple(instructions)


def _compile_upstream_feedback(
    source: CircuitIR,
    compiler: _PreparedNativeTopology,
    *,
    seed: int = 19,
    initial_layout: tuple[int, ...] | None = None,
    preserve_branch_anchors: bool = False,
) -> _UpstreamFeedbackCompilation:
    """Compile inline measurement, reset, Boolean predicates, and parity assignments."""
    width = compiler.coupling.n_qubits
    slots = compiler.active_slots
    if source.n_wires > (width if slots is None else len(slots)):
        raise ArtifactCompilationError(
            "logical feedback width exceeds the available physical target"
        )
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("compiler seed must be an unsigned 64-bit integer")
    classical_width = validate_classical_control(
        source.instructions, n_qubits=source.n_wires
    )
    native_layout = compiler._compact_initial_layout(source.n_wires, initial_layout)
    try:
        word, initial, final, branches = compiler.native.compile_feedback(
            _encode_feedback(source, preserve_branch_anchors=preserve_branch_anchors),
            source.n_wires,
            classical_width,
            seed,
            native_layout,
        )
        if slots is not None:
            initial = [slots[wire] for wire in initial]
            final = [slots[wire] for wire in final]
            branches = [
                (
                    path,
                    [slots[wire] for wire in wires],
                    [(slots[a], slots[b]) for a, b in swaps],
                )
                for path, wires, swaps in branches
            ]
        instructions = _decode_feedback(word, compiler, active_slots=slots)
    except (IndexError, ValueError, RuntimeError, OverflowError) as error:
        raise ArtifactCompilationError(str(error)) from error
    for placement in (initial, final):
        if (
            len(set(placement)) != source.n_wires
            or len(placement) != source.n_wires
            or any(not 0 <= slot < width for slot in placement)
        ):
            raise ArtifactCompilationError(
                "upstream feedback returned an invalid layout"
            )
    if initial_layout is not None and tuple(initial) != initial_layout:
        raise ArtifactCompilationError(
            "upstream compiler changed the requested initial layout"
        )
    if validate_classical_control(instructions, n_qubits=width) != classical_width:
        raise ArtifactCompilationError(
            "upstream feedback changed the classical register width"
        )
    program = replace(
        source,
        n_wires=width,
        shape=source.shape if width == source.n_wires else (2**width,),
        instructions=instructions,
    )
    traces = tuple(
        (tuple(path), tuple(slots), tuple(swaps)) for path, slots, swaps in branches
    )
    return _UpstreamFeedbackCompilation(
        program, tuple(initial), tuple(final), traces, initial_layout
    )
