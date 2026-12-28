"""Compatibility import for the dynamic circuit builder."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from flagquantum.circuit import Circuit
from flagquantum.core._register import RegisterIndex


class DynamicCircuit(Circuit):
    """Compatible Circuit subtype for existing dynamic program callers."""

    # Preserve the established fluent return annotations.
    def measure(
        self, qubit: int | RegisterIndex, *, classical_bit: int | None = None
    ) -> DynamicCircuit:
        """Measure a qubit and store its result in a classical bit."""
        super().measure(qubit, classical_bit=classical_bit)
        return self

    def reset(self, qubit: int | RegisterIndex) -> DynamicCircuit:
        """Reset a qubit to the computational zero state."""
        super().reset(qubit)
        return self

    def conditional(
        self,
        name: str,
        qubits: Iterable[int] | int,
        *,
        classical_bit: int | None = None,
        equals: int = 1,
        conditions: Mapping[int, int] | None = None,
        any_of: Iterable[Mapping[int, int]] | None = None,
        params: Mapping[str, Any] | None = None,
        matrix: Any | None = None,
    ) -> DynamicCircuit:
        """Append a gate controlled by previously defined classical bits."""
        super().conditional(
            name,
            qubits,
            classical_bit=classical_bit,
            equals=equals,
            conditions=conditions,
            any_of=any_of,
            params=params,
            matrix=matrix,
        )
        return self


# Preserve the released class locator for pickle and public type identity.
DynamicCircuit.__module__ = "flagquantum.runtime.dynamic.circuit"

__all__ = ("DynamicCircuit",)
