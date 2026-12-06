# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 CNOT per-port glyph protocol and Toffoli per-port glyph protocol.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/basic_gates/toffoli.py

"""Controlled-NOT presentation for scalar and shaped native register scores."""

from flagquantum.core.types.registers import Register
from flagquantum.drawer.registers.register_score import RegisterStep
from flagquantum.drawer.registers.register_score_data import SymbolClass


def controlled_not_qubit_symbol(
    step: RegisterStep, register: Register | None, index: tuple[int, ...] | None
) -> tuple[SymbolClass, dict[str, str | int | bool]]:
    """Preserve source control and target glyphs for CNOT and Toffoli."""
    if register is None:
        return "Text", {"text": "", "fontsize": 10}
    if register.name == "ctrl":
        return "Circle", {"filled": True}
    if register.name == "target":
        return "ModPlus", {}
    raise ValueError(f"Unknown wire symbol register name: {register.name}")
