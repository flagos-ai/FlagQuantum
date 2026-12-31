"""Compile local U† P U maps for sparse, real-valued Pauli expansions."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from numbers import Real

from flagquantum.core.ir import CircuitIR
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.stabilizer._gate_expansions import expand_gate
from flagquantum.simulation.stabilizer.engine import _GATE_NAMES

from ._packed import _ALPHABET, TABLES
from .clifford import _multiply_paulis

_AXES = {
    "rx": "X",
    "ry": "Y",
    "rz": "Z",
    "phase": "Z",
    "rxx": "XX",
    "ryy": "YY",
    "rzz": "ZZ",
    "t": "Z",
    "tdg": "Z",
}


@dataclass(frozen=True)
class Rule:
    """Local lookup for one or two qubits and an optional rotation branch."""

    a: int
    b: int
    delta: tuple[int, ...]
    factor: tuple[float, ...]
    branch: tuple[float, ...]
    generator: int


def _clifford(name: str, wires: tuple[int, ...]) -> Rule:
    a, b = 2 * wires[0], 2 * wires[-1]
    table = TABLES[name]
    delta = tuple((value & 15) ^ i for i, value in enumerate(table))
    factor = tuple(-1.0 if value & 16 else 1.0 for value in table)
    return Rule(a, b, delta, factor, (0.0,) * 16, 0)


def _local_phases(axis: str) -> tuple[int, ...]:
    return tuple(
        _multiply_paulis(
            axis, 0, (_ALPHABET[i & 3] + _ALPHABET[i >> 2])[: len(axis)], 0
        )[1]
        for i in range(16)
    )


_ROTATION_PHASES = {axis: _local_phases(axis) for axis in set(_AXES.values())}


def _rotation(axis: str, wires: tuple[int, ...], theta: float) -> Rule:
    # For anti-commuting P and Q the image is cos(theta) Q + i sin(theta) P Q.
    a, b = 2 * wires[0], 2 * wires[-1]
    generator = sum(
        _ALPHABET.index(c) << (2 * q) for c, q in zip(axis, wires, strict=True)
    )
    phases = _ROTATION_PHASES[axis]
    cosine, sine = math.cos(theta), math.sin(theta)
    factor = tuple(cosine if phase & 1 else 1.0 for phase in phases)
    branch = tuple(
        (-sine if phase == 1 else sine) if phase & 1 else 0.0 for phase in phases
    )
    return Rule(a, b, (0,) * 16, factor, branch, generator if sine else 0)


def rules(ir: CircuitIR) -> Iterator[Rule]:
    """Reject unknown instructions and unbound or differentiable parameters."""

    for i, inst in enumerate(ir.instructions):
        name, wires = inst.name, inst.wires
        if (
            inst.matrix is not None
            or inst.metadata.get("is_channel")
            or inst.metadata.get("is_dynamic")
        ):
            raise CapabilityError(f"instruction {i} requires a static named gate")
        if name in _AXES:
            if name in ("t", "tdg"):
                theta = math.pi / 4 if name == "t" else -math.pi / 4
            else:
                angle = inst.params["theta"]
                if (
                    not isinstance(angle, Real)
                    or isinstance(angle, bool)
                    or not math.isfinite(angle)
                ):
                    raise ValidationError(
                        f"instruction {i} requires a finite real scalar angle"
                    )
                theta = float(angle)
            yield _rotation(_AXES[name], wires, theta)
        elif name in _GATE_NAMES:
            yield _clifford(_GATE_NAMES[name], wires)
        else:
            expansion = expand_gate(name, wires)
            if expansion is None:
                raise CapabilityError(
                    f"instruction {i} {name!r} cannot propagate sparse Paulis"
                )
            for gate, targets in expansion:
                yield _clifford(gate, targets)
