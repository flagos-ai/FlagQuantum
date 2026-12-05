"""Measurement-assisted unary iteration for structured Pauli SELECT."""

from __future__ import annotations

from typing import cast

from flagquantum.compiler.lowering.select_lowering import unary_select_ir
from flagquantum.core.ir.circuit import Instruction
from flagquantum.dynamic import DynamicCircuit


def lower_select_pauli_lcu_to_unary_iteration(
    instruction: Instruction,
) -> DynamicCircuit:
    """Build an executable dynamic circuit for one structured SELECT."""
    return cast(DynamicCircuit, DynamicCircuit.from_ir(unary_select_ir(instruction)))
