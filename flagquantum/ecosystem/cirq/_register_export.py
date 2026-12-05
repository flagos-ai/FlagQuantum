# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Register naming follows Qualtran v0.7.0 get_named_qubits.

"""Bind concrete FlagQuantum register ports to external Cirq qubits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from flagquantum.core.ir.circuit import ensure_circuit_ir
from flagquantum.core.types.registers import Register
from flagquantum.core.types.signatures import Signature

from .conversion import _cirq, _export_cirq
from .models import CirqConversionReport, CirqExportResult

_Qureg = NDArray[np.object_]


def _register_shape(register: Register) -> tuple[int, ...]:
    width = register.dtype.num_qubits
    shape = register.shape_symbolic
    if (
        type(width) is not int
        or width < 0
        or register.dtype.num_cbits != 0
        or any(type(extent) is not int or extent < 0 for extent in shape)
    ):
        raise ValueError(
            f"Cirq placement requires a concrete quantum register: {register.name}"
        )
    return (*register.shape, width)


def _named_qubits(cirq: Any, register: Register, shape: tuple[int, ...]) -> _Qureg:
    width = shape[-1]
    if len(shape) == 1:
        qubits = (
            [cirq.NamedQubit(register.name)]
            if width == 1
            else cirq.NamedQubit.range(width, prefix=register.name)
        )
        return np.array(qubits, dtype=object)
    qubits = np.empty(shape, dtype=object)
    for element in register.all_idxs():
        prefix = f"{register.name}[{', '.join(map(str, element))}]"
        for bit in range(width):
            suffix = "" if width == 1 else f"[{bit}]"
            qubits[element + (bit,)] = cirq.NamedQubit(prefix + suffix)
    return qubits


def export_register_cirq(
    program: Any,
    signature: Signature,
    wire_ports: Mapping[str, Sequence[int]],
    *,
    input_quregs: Mapping[str, Any] | None = None,
    output_quregs: Mapping[str, Any] | None = None,
    feedback_key_prefix: str | None = None,
    guarded_measurement_work: int | None = None,
    allow_lossy: bool = False,
) -> tuple[CirqExportResult, dict[str, _Qureg]]:
    """Place an export on named register qubits and return right ports.

    The native circuit owns its physical allocation. Unbound native qubits
    remain temporary lines. Right-only ports can use caller-supplied qubits
    or fresh generated names. Through ports keep their input qubits.
    This boundary preserves the ordinary export diagnostics and instruction
    order. A caller-supplied qubit array must match the register's shape with
    its bit axis last.
    With a feedback key prefix, each measurement receives a unique key formed
    from the prefix and its instruction index. Classical conditions read the
    latest write to their native slot.
    Guarded measurement may use a caller-owned clean physical qubit outside
    the register ports. The adapter restores that qubit to zero.
    """
    ir = ensure_circuit_ir(program)
    names = tuple(reg.name for reg in signature)
    left_names = {reg.name for reg in signature.lefts()}
    right_only = tuple(reg for reg in signature.rights() if reg.name not in left_names)
    if len(names) != len(set(names)) or set(wire_ports) != set(names):
        raise ValueError(
            "Cirq placement requires one native wire binding per unique register"
        )
    if input_quregs is not None and set(input_quregs) != left_names:
        raise ValueError("Cirq input placement must bind exactly the left registers")
    if output_quregs is not None and set(output_quregs) != {
        reg.name for reg in right_only
    }:
        raise ValueError(
            "Cirq output placement must bind exactly the right-only registers"
        )

    cirq = _cirq()
    placed: dict[int, Any] = {}
    occupied: set[Any] = set()
    all_ports: dict[str, _Qureg] = {}
    supplied_ports = {**(input_quregs or {}), **(output_quregs or {})}
    # Reserve all caller-owned qubits before generating names.
    registers = sorted(
        (*signature.lefts(), *right_only),
        key=lambda reg: reg.name not in supplied_ports,
    )
    for register in registers:
        name = register.name
        shape = _register_shape(register)
        supplied_port = name in supplied_ports
        if supplied_port:
            supplied = supplied_ports[name]
            qubits = np.array(
                [supplied] if isinstance(supplied, cirq.Qid) else supplied, dtype=object
            )
        else:
            qubits = _named_qubits(cirq, register, shape)
        if qubits.shape != shape:
            raise ValueError(
                f"Cirq register {name!r} requires qubit array shape {shape}"
            )
        wires = wire_ports[name]
        if len(wires) != qubits.size:
            raise ValueError(
                f"Cirq register {name!r} requires {qubits.size} native wires"
            )
        for index, (wire, qubit) in enumerate(zip(wires, qubits.flat, strict=True)):
            if type(wire) is not int or not 0 <= wire < ir.n_wires or wire in placed:
                raise ValueError(
                    "Cirq placement requires distinct in-range native wires"
                )
            if not isinstance(qubit, cirq.Qid) or qubit.dimension != 2:
                raise ValueError("Cirq placement requires two-dimensional qubits")
            if supplied_port and qubit in occupied:
                raise ValueError("Cirq placement requires distinct qubits")
            while qubit in occupied:
                qubit = cirq.NamedQubit(f"{qubit}_")
            qubits.flat[index] = qubit
            placed[wire] = qubit
            occupied.add(qubit)
        all_ports[name] = qubits

    if guarded_measurement_work is not None and guarded_measurement_work in placed:
        raise ValueError("Cirq guarded measurement work cannot be a register port")

    for wire in range(ir.n_wires):
        if wire in placed:
            continue
        qubit = cirq.LineQubit(wire)
        name = f"__fq_work_{wire}"
        while qubit in occupied:
            qubit = cirq.NamedQubit(name)
            name += "_"
        placed[wire] = qubit
        occupied.add(qubit)

    exported = _export_cirq(
        ir,
        allow_lossy=allow_lossy,
        include_inverse_phases=True,
        feedback_key_prefix=feedback_key_prefix,
        guarded_measurement_work=guarded_measurement_work,
    )
    circuit = exported.circuit.transform_qubits(lambda qubit: placed[qubit.x])
    return CirqExportResult(circuit, cast(CirqConversionReport, exported.report)), {
        reg.name: all_ports[reg.name] for reg in signature.rights()
    }
