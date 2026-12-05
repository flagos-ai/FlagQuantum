"""Compile FlagQuantum circuits and IR to QCIS text.

QCIS-native cloud backends consume a small native instruction set. This module
serializes FlagQuantum's unified IR directly to that native form without a QASM
round trip.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR

from ...core.parameters import is_parameterized_value, parameter_names_in_value
from ..lowering.operator_lowering import require_static_gate_program, validate_lowering

_PI = round(math.pi, 6)


@dataclass(frozen=True)
class QCISInstruction:
    """A single QCIS-native instruction."""

    name: str
    qubits: tuple[int, ...]
    args: tuple[float | int, ...] = ()

    def __str__(self) -> str:
        parts = [self.name.upper()]
        parts.extend(f"Q{qubit}" for qubit in self.qubits)
        for value in self.args:
            if (
                isinstance(value, float)
                and self.name.lower() == "rz"
                and abs(abs(value) - math.pi) < 1e-12
            ):
                value = math.copysign(math.pi - 1e-10, value)
            parts.append(str(value))
        return " ".join(parts)


def _as_ir(program: Any) -> CircuitIR:
    if isinstance(program, CircuitIR):
        return program
    if hasattr(program, "to_ir"):
        ir = program.to_ir()
        if not isinstance(ir, CircuitIR):
            raise TypeError("QCIS export requires to_ir() to return a CircuitIR.")
        return ir
    raise TypeError("QCIS export expects a FlagQuantum Circuit or CircuitIR.")


def _to_float(value: Any) -> float:
    if is_parameterized_value(value):
        names = ", ".join(parameter_names_in_value(value))
        raise ValueError(
            f"Unbound circuit parameter(s): {names}. Call bind_parameters first."
        )
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("QCIS export requires scalar gate parameters.")
        return float(value.detach().reshape(()).cpu())
    return float(value)


def _param(params: Mapping[str, Any], *names: str) -> tuple[float, ...]:
    values = []
    for name in names:
        if name not in params:
            raise ValueError(f"Missing parameter {name!r} for QCIS export.")
        values.append(_to_float(params[name]))
    return tuple(values)


def _one(name: str, qubit: int, *args: float | int) -> list[QCISInstruction]:
    return [QCISInstruction(name, (qubit,), tuple(args))]


def _cx(control: int, target: int) -> list[QCISInstruction]:
    return [
        QCISInstruction("y2m", (target,)),
        QCISInstruction("cz", (control, target)),
        QCISInstruction("y2p", (target,)),
    ]


def _decompose(
    name: str, qubits: tuple[int, ...], params: Mapping[str, Any]
) -> list[QCISInstruction]:
    if name in {"measure", "measure_allz", "barrier"}:
        return []
    if name in {"i", "id"}:
        return _one("i", qubits[0], 60)
    if name == "x":
        return _one("x2p", qubits[0]) + _one("x2p", qubits[0])
    if name == "y":
        return _one("y2p", qubits[0]) + _one("y2p", qubits[0])
    if name == "z":
        return _one("rz", qubits[0], _PI)
    if name == "h":
        return _one("y2m", qubits[0]) + _one("rz", qubits[0], _PI)
    if name == "sx":
        return _one("x2p", qubits[0])
    if name == "sxdg":
        return _one("x2m", qubits[0])
    if name == "s":
        return _one("rz", qubits[0], _PI / 2)
    if name == "sdg":
        return _one("rz", qubits[0], -_PI / 2)
    if name == "t":
        return _one("rz", qubits[0], _PI / 4)
    if name == "tdg":
        return _one("rz", qubits[0], -_PI / 4)
    if name == "rx":
        (theta,) = _param(params, "theta")
        return (
            _one("y2m", qubits[0])
            + _one("rz", qubits[0], theta)
            + _one("y2p", qubits[0])
        )
    if name == "ry":
        (theta,) = _param(params, "theta")
        return (
            _one("x2p", qubits[0])
            + _one("rz", qubits[0], theta)
            + _one("x2m", qubits[0])
        )
    if name == "rz":
        (theta,) = _param(params, "theta")
        return _one("rz", qubits[0], theta)
    if name == "phase":
        (theta,) = _param(params, "theta")
        return _one("rz", qubits[0], theta)
    if name in {"u", "u3"}:
        theta, phi, lbd = _param(params, "theta", "phi", "lbd")
        return (
            _one("rz", qubits[0], lbd)
            + _one("x2p", qubits[0])
            + _one("rz", qubits[0], theta)
            + _one("x2m", qubits[0])
            + _one("rz", qubits[0], phi)
        )
    if name == "u1":
        (theta,) = _param(params, "theta")
        return _one("rz", qubits[0], theta)
    if name == "u2":
        phi, lbd = _param(params, "phi", "lbd")
        return _decompose("u3", qubits, {"theta": math.pi / 2, "phi": phi, "lbd": lbd})
    if name == "cx":
        return _cx(qubits[0], qubits[1])
    if name == "cy":
        return (
            _one("x2p", qubits[1])
            + [QCISInstruction("cz", qubits)]
            + _one("x2m", qubits[1])
        )
    if name == "cz":
        return [QCISInstruction("cz", qubits)]
    if name == "swap":
        return (
            _cx(qubits[0], qubits[1])
            + _cx(qubits[1], qubits[0])
            + _cx(qubits[0], qubits[1])
        )
    if name in {"iswap", "iswapdg"}:
        phase = "s" if name == "iswap" else "sdg"
        return (
            _decompose("cz", qubits, {})
            + _decompose("swap", qubits, {})
            + _decompose(phase, (qubits[0],), {})
            + _decompose(phase, (qubits[1],), {})
        )
    if name == "ch":
        control, target = qubits
        return (
            _decompose("s", (target,), {})
            + _decompose("h", (target,), {})
            + _decompose("t", (target,), {})
            + _decompose("cx", (control, target), {})
            + _decompose("tdg", (target,), {})
            + _decompose("h", (target,), {})
            + _decompose("sdg", (target,), {})
        )
    if name in {"csx", "csxdg"}:
        control, target = qubits
        theta = math.pi / 2 if name == "csx" else -math.pi / 2
        return (
            _decompose("h", (target,), {})
            + _decompose("cphase", (control, target), {"theta": theta})
            + _decompose("h", (target,), {})
        )
    if name == "dcx":
        left, right = qubits
        return _decompose("cx", (left, right), {}) + _decompose("cx", (right, left), {})
    if name == "cphase":
        (theta,) = _param(params, "theta")
        half = theta / 2
        control, target = qubits
        return (
            _decompose("rz", (target,), {"theta": half})
            + _decompose("cx", (control, target), {})
            + _decompose("rz", (target,), {"theta": -half})
            + _decompose("cx", (control, target), {})
            + _decompose("rz", (control,), {"theta": half})
        )
    if name == "ecr":
        left, right = qubits
        return (
            _decompose("s", (left,), {})
            + _decompose("sx", (right,), {})
            + _decompose("cx", (left, right), {})
            + _decompose("tdg", (left,), {})
            + _decompose("x", (left,), {})
            + _decompose("tdg", (left,), {})
        )
    if name == "rzz":
        (theta,) = _param(params, "theta")
        return (
            _cx(qubits[0], qubits[1])
            + _one("rz", qubits[1], theta)
            + _cx(qubits[0], qubits[1])
        )
    if name == "rxx":
        (theta,) = _param(params, "theta")
        return (
            _decompose("h", (qubits[0],), {})
            + _decompose("h", (qubits[1],), {})
            + _decompose("rzz", qubits, {"theta": theta})
            + _decompose("h", (qubits[0],), {})
            + _decompose("h", (qubits[1],), {})
        )
    if name == "ryy":
        (theta,) = _param(params, "theta")
        return (
            _decompose("rx", (qubits[0],), {"theta": math.pi / 2})
            + _decompose("rx", (qubits[1],), {"theta": math.pi / 2})
            + _decompose("rzz", qubits, {"theta": theta})
            + _decompose("rx", (qubits[0],), {"theta": -math.pi / 2})
            + _decompose("rx", (qubits[1],), {"theta": -math.pi / 2})
        )
    if name == "ccx":
        q0, q1, q2 = qubits
        out: list[QCISInstruction] = []
        for gate, gate_qubits, gate_params in (
            ("h", (q2,), {}),
            ("cx", (q1, q2), {}),
            ("tdg", (q2,), {}),
            ("cx", (q0, q2), {}),
            ("t", (q2,), {}),
            ("cx", (q1, q2), {}),
            ("tdg", (q2,), {}),
            ("cx", (q0, q2), {}),
            ("t", (q1,), {}),
            ("t", (q2,), {}),
            ("h", (q2,), {}),
            ("cx", (q0, q1), {}),
            ("t", (q0,), {}),
            ("tdg", (q1,), {}),
            ("cx", (q0, q1), {}),
        ):
            out.extend(_decompose(gate, gate_qubits, gate_params))
        return out
    raise NotImplementedError(f"Gate {name!r} has no QCIS decomposition.")


def emit_qcis(program: Any) -> str:
    """Compile a FlagQuantum circuit or IR to QCIS text."""

    ir = _as_ir(program)
    validate_lowering(ir, "qcis")
    require_static_gate_program(ir, language="QCIS")
    lines: list[str] = []
    for instruction in ir.instructions:
        for native in _decompose(
            instruction.name.lower(), instruction.wires, instruction.params
        ):
            lines.append(str(native))
    return "\n".join(lines)


__all__ = ("emit_qcis",)
