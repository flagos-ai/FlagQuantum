# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 the register presentation comparison helper.

"""Compare register presentation through the existing Drawer callback."""

from collections.abc import Sequence

from flagquantum.core.types.registers import Register
from flagquantum.drawer.registers.register_score import RegisterStep
from flagquantum.drawer.registers.register_score_data import (
    RegisterWireSymbolSupplier,
    SymbolClass,
)


def assert_register_wire_symbols(
    registers: Sequence[Register],
    step: RegisterStep,
    supplier: RegisterWireSymbolSupplier,
    expected: Sequence[str | tuple[SymbolClass, dict[str, str | int | bool]]],
) -> None:
    """Check source-order logical elements using text or full symbol records.

    Scalar callbacks receive (0,), matching the frozen testing helper. Shaped
    registers use row-major indices, including no visits for an empty axis.
    As in the source, surplus expectations are ignored and shortages raise
    IndexError at the first missing expectation.
    """
    position = 0
    for register in registers:
        indices = register.all_idxs() if register.shape else iter(((0,),))
        for index in indices:
            symbol = supplier(step, register, index)
            expectation = expected[position]
            if isinstance(expectation, str):
                text = symbol[1].get("text")
                assert (
                    text == expectation
                ), f"Wire symbol {text} does not match expected {expectation}"
            else:
                assert (
                    symbol == expectation
                ), f"Wire symbol {symbol} does not match expected {expectation}"
            position += 1
