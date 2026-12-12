"""Qubit selection shared by explicit simulator bridges."""

import operator
from collections.abc import Sequence


def _select_qubits(qubits: Sequence[int] | None, n_qubits: int) -> tuple[int, ...]:
    if qubits is None:
        return tuple(range(n_qubits))
    normalized: list[int] = []
    for qubit in qubits:
        if isinstance(qubit, bool):
            raise TypeError("wires must contain integers, not bools")
        try:
            normalized.append(int(operator.index(qubit)))
        except TypeError:
            raise TypeError("wires must contain integers") from None
    selected = tuple(normalized)
    if not selected:
        raise ValueError("wires must not be empty")
    if len(set(selected)) != len(selected):
        raise ValueError("wires must be unique")
    if any(qubit < 0 or qubit >= n_qubits for qubit in selected):
        raise ValueError(f"wires must be in range [0, {n_qubits})")
    return selected
