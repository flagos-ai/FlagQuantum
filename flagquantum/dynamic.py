"""Compatibility import for the dynamic circuit builder."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch

from flagquantum.circuit import Circuit
from flagquantum.core.runtime_config import RuntimeConfig


class DynamicCircuit(Circuit):
    """Compatible Circuit subtype for existing dynamic program callers."""

    def __init__(
        self,
        n_qubits: int | None = None,
        *,
        n_wires: int | None = None,
        nqubits: int | None = None,
        bsz: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        inputs: torch.Tensor | None = None,
        config: RuntimeConfig | None = None,
    ) -> None:
        """Keep the stable dynamic constructor independent of mixed layouts."""
        super().__init__(
            n_qubits,
            n_wires=n_wires,
            nqubits=nqubits,
            bsz=bsz,
            device=device,
            dtype=dtype,
            inputs=inputs,
            config=config,
        )

    # Preserve the established fluent return annotations.
    def measure(
        self, qubit: int, *, classical_bit: int | None = None
    ) -> DynamicCircuit:
        """Measure a qubit and store its result in a classical bit."""
        super().measure(qubit, classical_bit=classical_bit)
        return self

    def reset(self, qubit: int) -> DynamicCircuit:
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
