"""Translate the native target-independent optimizer's word to CircuitIR."""

from dataclasses import replace
from importlib import import_module
from math import remainder, tau

from ...core.ir.circuit import CircuitIR, Instruction
from ...core.operators.schema import get_operator_schema
from ...errors import CompilationError
from ..artifacts.upstream_static_compilation import (
    _UNITARY_PARAMETER_NAMES,
    _upstream_matrix_values,
)
from ..registers.primitives.global_phase import scalar_phase_ir
from .one_qubit_optimization import _scalar_angle
from .pipeline import _with_recorded_level


def optimize_targetless(source: CircuitIR) -> CircuitIR:
    """Optimize a bound static word without changing logical operand order."""
    try:
        extension = import_module("flagquantum.compiler._upstream_compiler")
    except ImportError as error:
        raise CompilationError(
            "the native optimizer extension is unavailable"
        ) from error

    try:
        word, phase = extension.compile_targetless_circuit(
            replace(source, observables=()) if source.observables else source,
            _UNITARY_PARAMETER_NAMES,
            _scalar_angle,
            _upstream_matrix_values,
        )
    except (OverflowError, RuntimeError, ValueError) as error:
        raise CompilationError(str(error)) from error

    instructions = []
    for opcode, wires, angles, matrix in word:
        if matrix is None:
            schema = get_operator_schema("cphase" if opcode == "cp" else opcode)
            if schema is None or not schema.unitary:
                raise CompilationError(f"unsupported native optimizer output: {opcode}")
            params = dict(zip(schema.parameters, angles, strict=True))
            instructions.append(Instruction(schema.opcode, tuple(wires), params))
        else:
            import torch

            instructions.append(
                Instruction(
                    "unitary",
                    tuple(wires),
                    matrix=torch.tensor(matrix, dtype=torch.complex128),
                )
            )
    instructions.extend(scalar_phase_ir(0, remainder(phase, tau)))
    return _with_recorded_level(replace(source, instructions=tuple(instructions)), 2)
