# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 x_basis.py and z_basis.py qubit symbols.
# https://github.com/quantumlib/Qualtran/tree/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/basic_gates

"""Native score labels for basis vectors and Pauli atoms."""

from typing import Literal

from flagquantum.core.types.registers import Register
from flagquantum.drawer.registers.register_score import RegisterStep
from flagquantum.drawer.registers.register_score_data import SymbolClass
from flagquantum.drawer.symbols.partition_symbols import partition_qubit_symbol


def basis_vector_qubit_symbol(
    step: RegisterStep,
    register: Register | None,
    index: tuple[int, ...] | None,
    *,
    label: str,
) -> tuple[SymbolClass, dict[str, str | int | bool]]:
    """Use the vector value and the existing directional register glyph."""
    symbol, attributes = partition_qubit_symbol(step, register, ())
    return symbol, attributes if register is None else {"text": label}


def pauli_basis_qubit_symbol(
    step: RegisterStep,
    register: Register | None,
    index: tuple[int, ...] | None,
    *,
    gate: Literal["x", "y", "z", "cy", "cz"],
) -> tuple[SymbolClass, dict[str, str | int | bool]]:
    """Preserve source Pauli titles, labels and CZ name validation."""
    if register is None:
        return "Text", {"text": "X" if gate == "x" else "", "fontsize": 10}
    if gate == "x":
        return "ModPlus", {}
    if gate in {"y", "z"}:
        return "TextBox", {"text": gate.upper()}
    if gate == "cy":
        if register.name == "ctrl":
            return "Circle", {"filled": True}
        if register.name == "target":
            return "TextBox", {"text": "Y"}
        raise ValueError(f"Unknown register {register}.")
    if register.name in {"q1", "q2"}:
        return "Circle", {"filled": True}
    raise ValueError(f"Unknown wire symbol register name: {register.name}")
