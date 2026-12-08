"""Translate the native target-independent optimizer's word to CircuitIR."""

import struct
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from importlib import import_module
from math import remainder, tau

from ...core.ir.circuit import CircuitIR, Instruction
from ...core.operators.schema import OperatorSchema, get_operator_schema
from ...errors import CompilationError
from ..artifacts.upstream_static_compilation import (
    _UNITARY_PARAMETER_NAMES,
    _MatrixValues,
    _upstream_matrix_values,
)
from ..registers.primitives.global_phase import scalar_phase_ir
from .one_qubit_optimization import _scalar_angle
from .pipeline import _with_recorded_level

_CompileWord = Callable[
    [
        CircuitIR,
        dict[str, tuple[str, ...]],
        Callable[[object], float | None],
        Callable[[Instruction], _MatrixValues],
    ],
    tuple[bytes, float],
]
_GateRecords = dict[int, tuple[OperatorSchema, struct.Struct]]
_MATRIX_WIRES = {254: struct.Struct("=I"), 255: struct.Struct("=II")}


@cache
def _native_targetless_backend() -> tuple[_CompileWord, _GateRecords]:
    try:
        extension = import_module("flagquantum.compiler._upstream_compiler")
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
    return extension.compile_targetless_circuit, records


def _decode_word(word: bytes, records: _GateRecords) -> list[Instruction]:
    instructions = []
    cursor = 0
    while cursor < len(word):
        tag = word[cursor]
        cursor += 1
        if (matrix_wires := _MATRIX_WIRES.get(tag)) is not None:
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
        else:
            if tag not in records:
                raise CompilationError(
                    f"unsupported native optimizer output tag: {tag}"
                )
            schema, record = records[tag]
            values = record.unpack_from(word, cursor)
            wires, angles = values[: schema.arity], values[schema.arity :]
            params = dict(zip(schema.parameters, angles, strict=True))
            instructions.append(Instruction(schema.opcode, wires, params))
            cursor += record.size
    return instructions


def optimize_targetless(source: CircuitIR) -> CircuitIR:
    """Optimize a bound static word without changing logical operand order."""
    compile_word, records = _native_targetless_backend()
    try:
        word, phase = compile_word(
            replace(source, observables=()) if source.observables else source,
            _UNITARY_PARAMETER_NAMES,
            _scalar_angle,
            _upstream_matrix_values,
        )
        instructions = _decode_word(word, records)
    except (OverflowError, RuntimeError, ValueError, struct.error) as error:
        raise CompilationError(str(error)) from error

    instructions.extend(scalar_phase_ir(0, remainder(phase, tau)))
    return _with_recorded_level(source, 2, instructions=tuple(instructions))
