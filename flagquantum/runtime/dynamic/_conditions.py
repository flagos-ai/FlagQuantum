"""Shared classical-condition helpers for dynamic circuit layers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flagquantum.core.ir.circuit import Instruction

from ...core.classical.control import (
    validate_classical_control,
)

if TYPE_CHECKING:
    from flagquantum.dynamic import DynamicCircuit


def instruction_conditions(
    instruction: Instruction,
) -> tuple[tuple[int, int], ...]:
    if "condition_clauses" in instruction.metadata:
        raise ValueError(
            "this path evaluates one conjunction of classical conditions; a "
            "disjunction of them is evaluated by run_dynamic, "
            "DynamicCircuit.density_matrix, and the OpenQASM 3 export instead"
        )
    if "conditions" in instruction.metadata:
        return tuple(
            (int(bit), int(value)) for bit, value in instruction.metadata["conditions"]
        )
    return ()


def instruction_condition_clauses(
    instruction: Instruction,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    if (
        "conditions" in instruction.metadata
        and "condition_clauses" in instruction.metadata
    ):
        raise ValueError(
            "instruction cannot define both conditions and condition_clauses"
        )
    if "condition_clauses" in instruction.metadata:
        try:
            return tuple(
                tuple((int(bit), int(value)) for bit, value in clause)
                for clause in instruction.metadata["condition_clauses"]
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "condition_clauses must contain integer bit/value pairs"
            ) from exc
    conditions = instruction_conditions(instruction)
    return (conditions,) if conditions else ()


def classical_width(circuit: DynamicCircuit) -> int:
    return validate_classical_control(
        circuit._instructions,
        n_qubits=circuit.n_qubits,
    )


__all__ = (
    "classical_width",
    "instruction_condition_clauses",
    "instruction_conditions",
)
