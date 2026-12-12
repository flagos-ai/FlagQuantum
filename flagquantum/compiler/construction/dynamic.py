"""Dynamic instruction construction without Runtime or execution dependencies."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from flagquantum.core.classical.control import validate_classical_control
from flagquantum.core.classical.control import (
    validate_condition_clauses as _validate_condition_clauses,
)
from flagquantum.core.classical.control import (
    validate_disjunctive_clauses as _validate_disjunctive_clauses,
)
from flagquantum.core.ir.circuit import Instruction
from flagquantum.errors import ValidationError


def append_dynamic_instruction(
    instructions: list[Instruction], instruction: Instruction, *, n_qubits: int
) -> None:
    """Validate the candidate instruction against the recorded control flow before appending."""
    validate_classical_control((*instructions, instruction), n_qubits=n_qubits)
    instructions.append(instruction)


def _disjunctive_clauses(
    any_of: Iterable[Mapping[int, int]],
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Turn the clauses a caller wrote into the one spelling the IR stores."""

    clauses: list[tuple[tuple[int, int], ...]] = []
    for clause in any_of:
        if not isinstance(clause, Mapping):
            raise ValidationError(
                "any_of takes one mapping per clause, from a classical bit to the "
                "value that bit must hold"
            )
        if not clause:
            raise ValidationError("an any_of clause must test at least one bit")
        clauses.append(
            tuple(sorted((int(bit), int(value)) for bit, value in clause.items()))
        )
    return _validate_disjunctive_clauses(
        tuple(sorted(clauses, key=lambda item: (len(item), item)))
    )


def conditional_instruction(
    name: str,
    qubits: Iterable[int] | int,
    *,
    classical_bit: int | None = None,
    equals: int = 1,
    conditions: Mapping[int, int] | None = None,
    any_of: Iterable[Mapping[int, int]] | None = None,
    params: Mapping[str, Any] | None = None,
    matrix: Any | None = None,
) -> Instruction:
    """Construct a checked classically conditioned instruction."""
    if matrix is None and name in {"measure", "reset"}:
        raise ValidationError(
            f"a conditional {name} is not constructible: {name} projects a qubit and writes or discards a classical outcome rather than applying a matrix, so append it unconditionally and condition the gate that reads its bit"
        )
    if any_of is not None:
        if classical_bit is not None or conditions is not None:
            raise ValidationError(
                "state the condition once: any_of replaces classical_bit and conditions rather than combining with them"
            )
        metadata: Mapping[str, Any] = {
            "condition_clauses": _disjunctive_clauses(any_of)
        }
    else:
        if conditions is not None and classical_bit is not None:
            raise ValidationError("use either classical_bit or conditions, not both")
        raw_conditions = (
            {int(classical_bit): int(equals)}
            if classical_bit is not None
            else {int(bit): int(value) for bit, value in (conditions or {}).items()}
        )
        if not raw_conditions:
            raise ValidationError(
                "conditional gate requires at least one classical condition"
            )
        clause = tuple(sorted(raw_conditions.items()))
        _validate_condition_clauses((clause,))
        metadata = {"conditions": clause}
    qubit_tuple = (
        (int(qubits),)
        if isinstance(qubits, int)
        else tuple(int(qubit) for qubit in qubits)
    )
    return Instruction(
        name, qubit_tuple, params=dict(params or {}), matrix=matrix, metadata=metadata
    )


def measurement_instruction(
    qubit: int, *, classical_bit: int | None = None
) -> Instruction:
    """Construct a mid-circuit measurement with an explicit classical destination."""
    bit = int(qubit if classical_bit is None else classical_bit)
    if bit < 0:
        raise ValidationError("classical_bit must be non-negative")
    return Instruction(
        "measure", (int(qubit),), metadata={"is_dynamic": True, "classical_bit": bit}
    )


def reset_instruction(qubit: int) -> Instruction:
    """Construct a reset instruction without executing it."""
    return Instruction("reset", (int(qubit),), metadata={"is_dynamic": True})
