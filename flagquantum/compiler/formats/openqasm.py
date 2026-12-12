"""Compile canonical FlagQuantum IR to OpenQASM 2 or OpenQASM 3 text."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction, ensure_circuit_ir
from flagquantum.core.operators.schema import canonical_opcode, get_operator_schema

from ...core.parameters import is_parameterized_value, parameter_names_in_value
from ..lowering.operator_lowering import require_static_gate_program, validate_lowering
from .openqasm_gates import EMITTED_GATES as _DIRECT_GATES


def _format_number(value: Any) -> str:
    if is_parameterized_value(value):
        names = ", ".join(parameter_names_in_value(value))
        raise ValueError(
            f"Unbound circuit parameter(s): {names}. Call bind_parameters first."
        )
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("OpenQASM emission requires scalar gate parameters.")
        value = value.detach().reshape(()).cpu().item()
    if not isinstance(value, Real):
        raise TypeError(f"OpenQASM gate parameter must be real, got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("OpenQASM gate parameters must be finite.")
    return repr(number)


def _parameter_text(instruction: Instruction) -> str:
    schema = get_operator_schema(instruction.name)
    if schema is None:
        raise ValueError(f"OpenQASM cannot emit unknown gate {instruction.name!r}.")
    if not schema.parameters:
        return ""
    values = []
    for name in schema.parameters:
        if name not in instruction.params:
            raise ValueError(
                f"OpenQASM gate {schema.opcode!r} is missing parameter {name!r}."
            )
        values.append(_format_number(instruction.params[name]))
    return f"({', '.join(values)})"


def _gate(name: str, qubits: tuple[int, ...], parameter_text: str = "") -> str:
    operands = ", ".join(f"q[{qubit}]" for qubit in qubits)
    return f"{name}{parameter_text} {operands};"


def _rotation(name: str, theta: str, qubit: int) -> str:
    return _gate(name, (qubit,), f"({theta})")


def _rzz(theta: str, left: int, right: int) -> list[str]:
    return [
        _gate("cx", (left, right)),
        _rotation("rz", theta, right),
        _gate("cx", (left, right)),
    ]


def _interaction_lines(opcode: str, theta: str, qubits: tuple[int, ...]) -> list[str]:
    left, right = qubits
    if opcode == "rzz":
        return _rzz(theta, left, right)
    if opcode == "rxx":
        return [
            _gate("h", (left,)),
            _gate("h", (right,)),
            *_rzz(theta, left, right),
            _gate("h", (left,)),
            _gate("h", (right,)),
        ]
    half_pi = repr(math.pi / 2)
    return [
        _rotation("rx", half_pi, left),
        _rotation("rx", half_pi, right),
        *_rzz(theta, left, right),
        _rotation("rx", f"-{half_pi}", left),
        _rotation("rx", f"-{half_pi}", right),
    ]


def _instruction_lines(instruction: Instruction, *, version: float) -> list[str]:
    if instruction.matrix is not None:
        raise ValueError("OpenQASM emission does not support arbitrary matrix gates.")
    opcode = canonical_opcode(instruction.name)
    parameters = _parameter_text(instruction)
    if opcode in {"rxx", "ryy", "rzz"}:
        return _interaction_lines(opcode, parameters[1:-1], instruction.wires)
    if version == 3.0 and opcode == "u1":
        return [_gate("p", instruction.wires, parameters)]
    if version == 3.0 and opcode == "u2":
        phi, lbd = (_format_number(instruction.params[name]) for name in ("phi", "lbd"))
        return [_gate("U", instruction.wires, f"({math.pi / 2!r}, {phi}, {lbd})")]
    if version == 3.0 and opcode == "u3":
        return [_gate("U", instruction.wires, parameters)]
    if opcode == "phase":
        return [_gate("p" if version == 3.0 else "u1", instruction.wires, parameters)]
    if opcode == "cphase":
        return [_gate("cp" if version == 3.0 else "cu1", instruction.wires, parameters)]
    if opcode in {"iswap", "iswapdg"}:
        left, right = instruction.wires
        phase = "s" if opcode == "iswap" else "sdg"
        return [
            _gate("cz", (left, right)),
            _gate("swap", (left, right)),
            _gate(phase, (left,)),
            _gate(phase, (right,)),
        ]
    if opcode == "ch":
        control, target = instruction.wires
        return [
            _gate("s", (target,)),
            _gate("h", (target,)),
            _gate("t", (target,)),
            _gate("cx", (control, target)),
            _gate("tdg", (target,)),
            _gate("h", (target,)),
            _gate("sdg", (target,)),
        ]
    if opcode in {"csx", "csxdg"}:
        control, target = instruction.wires
        angle = repr(math.pi / 2 if opcode == "csx" else -math.pi / 2)
        phase_name = "cp" if version == 3.0 else "cu1"
        return [
            _gate("h", (target,)),
            _gate(phase_name, (control, target), f"({angle})"),
            _gate("h", (target,)),
        ]
    if opcode == "dcx":
        left, right = instruction.wires
        return [_gate("cx", (left, right)), _gate("cx", (right, left))]
    if opcode == "ecr":
        left, right = instruction.wires
        return [
            _gate("s", (left,)),
            *(
                [_gate("sx", (right,))]
                if version == 3.0
                else [_gate("h", (right,)), _gate("s", (right,)), _gate("h", (right,))]
            ),
            _gate("cx", (left, right)),
            _gate("tdg", (left,)),
            _gate("x", (left,)),
            _gate("tdg", (left,)),
        ]
    if opcode == "sx":
        if version == 3.0:
            return [_gate("sx", instruction.wires)]
        qubit = instruction.wires
        return [_gate("h", qubit), _gate("s", qubit), _gate("h", qubit)]
    if opcode == "sxdg":
        if version == 3.0:
            return [f"pow(-1) @ {_gate('sx', instruction.wires)}"]
        qubit = instruction.wires
        return [_gate("h", qubit), _gate("sdg", qubit), _gate("h", qubit)]
    try:
        target_name = _DIRECT_GATES[opcode]
    except KeyError as exc:
        raise ValueError(f"OpenQASM cannot emit gate {opcode!r}.") from exc
    return [_gate(target_name, instruction.wires, parameters)]


def _validated_ir(program: Any, *, version: float) -> CircuitIR:
    ir = ensure_circuit_ir(program)
    validate_lowering(ir, "qasm")
    return require_static_gate_program(ir, language=f"OpenQASM {version:.1f}")


def emit_openqasm(
    program: Any,
    *,
    version: float = 3.0,
    result_qubits: tuple[int, ...] | None = None,
) -> str:
    """Return deterministic OpenQASM text for a canonical FlagQuantum program."""

    if version not in {2.0, 3.0}:
        raise ValueError("OpenQASM version must be 2.0 or 3.0.")
    ir = _validated_ir(program, version=version)
    projected = result_qubits is not None
    measured_qubits = (
        tuple(range(ir.n_wires)) if result_qubits is None else tuple(result_qubits)
    )
    if (
        not measured_qubits
        or len(set(measured_qubits)) != len(measured_qubits)
        or any(
            type(qubit) is not int or qubit < 0 or qubit >= ir.n_wires
            for qubit in measured_qubits
        )
    ):
        raise ValueError("OpenQASM result qubits must be unique in-range integers.")
    result_width = len(measured_qubits)
    if version == 2.0:
        lines = [
            "OPENQASM 2.0;",
            'include "qelib1.inc";',
            f"qreg q[{ir.n_wires}];",
            f"creg c[{result_width}];",
        ]
    else:
        lines = [
            "OPENQASM 3.0;",
            'include "stdgates.inc";',
            f"qubit[{ir.n_wires}] q;",
            f"bit[{result_width}] c;",
        ]
    for instruction in ir.instructions:
        lines.extend(_instruction_lines(instruction, version=version))
    if version == 2.0:
        lines.extend(
            f"measure q[{qubit}] -> c[{result}];"
            for result, qubit in enumerate(measured_qubits)
        )
    elif projected:
        lines.extend(
            f"c[{result}] = measure q[{qubit}];"
            for result, qubit in enumerate(measured_qubits)
        )
    else:
        lines.append("c = measure q;")
    return "\n".join(lines)


__all__ = ("emit_openqasm",)
