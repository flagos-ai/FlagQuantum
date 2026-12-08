"""Translate the native target-independent optimizer's word to CircuitIR."""

import struct
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from importlib import import_module
from math import pi, remainder
from operator import add

from ...core.classical.control import (
    CLASSICAL_CONTROL_KEYS,
    validate_classical_control,
)
from ...core.ir.circuit import CircuitIR, Instruction
from ...core.operators.schema import OperatorSchema, get_operator_schema
from ...core.runtime_config import RuntimeConfig
from ...errors import CompilationError
from ..artifacts.upstream_feedback_compilation import (
    _decode_feedback,
    _encode_feedback,
    _is_measurement_marker,
)
from ..artifacts.upstream_static_compilation import (
    _UNITARY_PARAMETER_NAMES,
    _MatrixValues,
    _upstream_matrix_values,
)
from .one_qubit_optimization import _scalar_angle
from .optimization_levels import DEFAULT_OPTIMIZATION_LEVEL
from .pipeline import _with_recorded_level

_AngleOperand = float | tuple[int]
_MergeAngles = Callable[[_AngleOperand, _AngleOperand], int]

_CompileWord = Callable[
    [
        CircuitIR,
        dict[str, tuple[str, ...]],
        Callable[[object], float | None],
        Callable[[Instruction], _MatrixValues | None],
        Callable[[object], int],
        _MergeAngles,
        int,
        int,
        bool,
    ],
    bytes,
]
_GateRecords = dict[int, tuple[OperatorSchema, struct.Struct]]
_PASSTHROUGH = 252
_POSITION = struct.Struct("=I")
_SYMBOLIC_GATE = 253
_SYMBOLIC_HEADER = struct.Struct("=BB")
_MATRIX_WIRES = {254: struct.Struct("=I"), 255: struct.Struct("=II")}


@cache
def _native_targetless_backend() -> tuple[_CompileWord, _GateRecords, int]:
    try:
        extension = import_module("flagquantum.compiler._native_compiler")
    except ImportError as error:
        raise CompilationError(
            "the native optimizer extension is unavailable"
        ) from error

    records = {}
    for tag, name in enumerate(extension.targetless_gate_names()):
        schema = get_operator_schema("cphase" if name == "cp" else name)
        if schema is not None and schema.unitary:
            records[tag] = (
                schema,
                struct.Struct(f"={schema.arity}I{len(schema.parameters)}d"),
            )
    registered = sum(1 << tag for tag in records)
    return extension.compile_targetless_circuit, records, registered


def _targetless_angle(value: object) -> float | None:
    angle = value if type(value) is float else _scalar_angle(value)
    # The upstream identity test measures infidelity, which is quadratic in
    # the angle. Defer near-singular angles so it cannot erase amplitudes.
    if angle is not None and abs(angle) < 16 * pi:
        residual = abs(remainder(angle, pi))
        if 0.0 < residual <= 8e-6:
            return None
    return angle


def _targetless_matrix_values(instruction: Instruction) -> _MatrixValues | None:
    matrix = getattr(instruction.matrix, "tensor", instruction.matrix)
    if getattr(matrix, "requires_grad", False) or getattr(matrix, "ndim", 2) != 2:
        return None
    try:
        return _upstream_matrix_values(instruction)
    except ValueError:
        # Keep matrices outside the decomposer's domain for the executor.
        return None


def _decode_word(
    word: bytes,
    records: _GateRecords,
    deferred_angles: list[object],
    source: tuple[Instruction, ...],
) -> list[Instruction]:
    instructions = []
    cursor = 0
    while cursor < len(word):
        tag = word[cursor]
        cursor += 1
        symbolic = 0
        if tag == _SYMBOLIC_GATE:
            tag, symbolic = _SYMBOLIC_HEADER.unpack_from(word, cursor)
            cursor += _SYMBOLIC_HEADER.size
        if (gate := records.get(tag)) is not None:
            schema, record = gate
            values = record.unpack_from(word, cursor)
            cursor += record.size
            if not schema.parameters:
                instructions.append(Instruction(schema.opcode, values))
                continue
            wires, angles = values[: schema.arity], values[schema.arity :]
            if symbolic:
                params = {
                    name: (
                        deferred_angles[int(angle)]
                        if symbolic & (1 << index)
                        else angle
                    )
                    for index, (name, angle) in enumerate(
                        zip(schema.parameters, angles, strict=True)
                    )
                }
            else:
                params = dict(zip(schema.parameters, angles, strict=True))
            instructions.append(Instruction(schema.opcode, wires, params))
            continue
        if tag == _PASSTHROUGH:
            (position,) = _POSITION.unpack_from(word, cursor)
            instructions.append(source[position])
            cursor += _POSITION.size
            continue
        matrix_wires = _MATRIX_WIRES.get(tag)
        if matrix_wires is None:
            raise CompilationError(f"unsupported native optimizer output tag: {tag}")
        import torch

        wires = matrix_wires.unpack_from(word, cursor)
        dimension = 1 << len(wires)
        cursor += matrix_wires.size
        end = cursor + 16 * dimension**2
        if end > len(word):
            raise CompilationError("incomplete matrix in the native optimizer word")
        # The tensor owns its writable buffer after the compiler call returns.
        matrix = torch.frombuffer(
            bytearray(memoryview(word)[cursor:end]), dtype=torch.complex128
        ).reshape(dimension, dimension)
        instructions.append(Instruction("unitary", wires, matrix=matrix))
        cursor = end
    return instructions


def _optimize_feedback(
    source: CircuitIR,
    remember_angle: Callable[[object], int],
    merge_angles: _MergeAngles,
    deferred_angles: list[object],
    optimization_level: int,
    synthesize_two_qubit: bool,
) -> tuple[Instruction, ...]:
    width = source.n_wires
    classical_width = validate_classical_control(
        (op for op in source if not _is_measurement_marker(op)), n_qubits=width
    )
    try:
        extension = import_module("flagquantum.compiler._native_compiler")
    except ImportError as error:
        raise CompilationError(
            "the native optimizer extension is unavailable"
        ) from error
    _, _, registered = _native_targetless_backend()
    passthrough: list[Instruction] = []
    try:
        word = extension.compile_targetless_feedback(
            width,
            classical_width,
            _encode_feedback(
                replace(source, measurements=(), observables=()),
                remember_angle=remember_angle,
                scalar_angle=_targetless_angle,
                preserve_branch_anchors=True,
                passthrough=passthrough,
            ),
            merge_angles,
            registered,
            optimization_level,
            synthesize_two_qubit,
        )
        instructions = _decode_feedback(
            word,
            None,
            deferred_angles=deferred_angles,
            passthrough=passthrough,
        )
    except (IndexError, OverflowError, RuntimeError, ValueError) as error:
        raise CompilationError(str(error)) from error
    output_width = validate_classical_control(
        (op for op in instructions if not _is_measurement_marker(op)), n_qubits=width
    )
    if output_width != classical_width:
        raise CompilationError(
            "target-independent feedback changed the classical width"
        )
    return instructions


def _optimized_instructions(
    source: CircuitIR, optimization_level: int, *, synthesize_two_qubit: bool = True
) -> tuple[Instruction, ...]:
    """Optimize instructions without changing logical operand order."""
    if optimization_level == 0:
        return source.instructions
    # Native passes see an unbound symbol. Binding and autograd continue to
    # read the exact original angle, even when the same value feeds many gates.
    deferred_angles: list[object] = []

    def remember_angle(angle: object) -> int:
        deferred_angles.append(angle)
        return len(deferred_angles) - 1

    def original_angle(operand: _AngleOperand) -> object:
        return deferred_angles[operand[0]] if isinstance(operand, tuple) else operand

    def merge_angles(left: _AngleOperand, right: _AngleOperand) -> int:
        return remember_angle(add(original_angle(left), original_angle(right)))

    if any(
        instruction.name in ("reset", "classical_xor")
        or (instruction.name == "measure" and not _is_measurement_marker(instruction))
        or any(
            key in instruction.metadata
            for key in CLASSICAL_CONTROL_KEYS
            if key != "is_dynamic"
        )
        for instruction in source.instructions
    ):
        return _optimize_feedback(
            source,
            remember_angle,
            merge_angles,
            deferred_angles,
            optimization_level,
            synthesize_two_qubit,
        )
    compile_word, records, registered = _native_targetless_backend()
    try:
        word = compile_word(
            replace(source, observables=()) if source.observables else source,
            _UNITARY_PARAMETER_NAMES,
            _targetless_angle,
            _targetless_matrix_values,
            remember_angle,
            merge_angles,
            registered,
            optimization_level,
            synthesize_two_qubit,
        )
        instructions = _decode_word(word, records, deferred_angles, source.instructions)
    except (IndexError, OverflowError, RuntimeError, ValueError, struct.error) as error:
        raise CompilationError(str(error)) from error

    return tuple(instructions)


def optimize_targetless(
    source: CircuitIR,
    *,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
    runtime_config: RuntimeConfig | None = None,
) -> CircuitIR:
    return _with_recorded_level(
        source,
        optimization_level,
        instructions=_optimized_instructions(source, optimization_level),
        runtime_config=runtime_config,
    )
