"""Protected dynamic-circuit frontend and execution admission boundary."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch

from flagquantum.circuit import Circuit
from flagquantum.compiler.construction.dynamic import (
    conditional_instruction,
    measurement_instruction,
    reset_instruction,
)
from flagquantum.core.classical.control import validate_classical_control
from flagquantum.core.ir.circuit import Instruction
from flagquantum.errors import CapabilityError


class DynamicCircuit(Circuit):
    """Circuit builder for mid-circuit measurement and classical feedback."""

    def _append_dynamic(self, instruction: Instruction) -> DynamicCircuit:
        validate_classical_control(
            (*self._instructions, instruction),
            n_qubits=self.n_qubits,
        )
        self._instructions.append(instruction)
        self._invalidate_execution_cache(instructions_changed=True)
        return self

    def measure(
        self, qubit: int, *, classical_bit: int | None = None
    ) -> DynamicCircuit:
        return self._append_dynamic(
            measurement_instruction(qubit, classical_bit=classical_bit)
        )

    def reset(self, qubit: int) -> DynamicCircuit:
        return self._append_dynamic(reset_instruction(qubit))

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
        """Append a gate that runs on the classical register's contents.

        One conjunction is stated with ``classical_bit`` or ``conditions``, and a
        disjunction of them with ``any_of``, which is the general form: any boolean
        function of the classical bits is a disjunction of conjunctions, so these
        two spellings reach every multi-bit condition rather than only the ones
        that happen to hold simultaneously.

        Args:
            name: Opcode of the gate to append.
            qubits: Qubits the gate acts on.
            classical_bit: One classical bit to test.
            equals: Value ``classical_bit`` must hold for the gate to run.
            conditions: One conjunction, from classical bit to required value.
            any_of: One mapping per clause, each mapping a conjunction the gate
                runs on. At least two clauses are required, because one clause is
                what ``conditions`` states.
            params: Gate parameters.
            matrix: Explicit matrix for an opcode no schema describes.

        Raises:
            ValidationError: If no condition is stated, if a clause tests a bit
                twice or against a value other than zero or one, if the clauses are
                not distinct and minimal, or if more than one spelling is used.

        Examples:
            Flip a data qubit unless both readouts agree:

            >>> from flagquantum.dynamic import DynamicCircuit
            >>> circuit = DynamicCircuit(3)
            >>> circuit = circuit.measure(0, classical_bit=0).measure(1, classical_bit=1)
            >>> _ = circuit.conditional("x", 2, any_of=({1: 0}, {0: 0}))
            >>> circuit.to_ir().instructions[-1].metadata["condition_clauses"]
            (((0, 0),), ((1, 0),))
        """

        return self._append_dynamic(
            conditional_instruction(
                name,
                qubits,
                classical_bit=classical_bit,
                equals=equals,
                conditions=conditions,
                any_of=any_of,
                params=params,
                matrix=matrix,
            )
        )

    def state(self, *, refresh: bool = False) -> torch.Tensor:
        if any(
            instruction.metadata.get("is_dynamic")
            or instruction.metadata.get("conditions")
            or instruction.metadata.get("condition_clauses")
            for instruction in self._instructions
        ):
            raise CapabilityError(
                "dynamic circuits require fq.experimental.dynamic.run_dynamic(..., shots=...)"
            )
        return super().state(refresh=refresh)


# Preserve the released class locator for pickle and public type identity.
DynamicCircuit.__module__ = "flagquantum.runtime.dynamic.circuit"

__all__ = ("DynamicCircuit",)
