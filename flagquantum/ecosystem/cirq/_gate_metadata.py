# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 CirqGateAsBloq and qubit/tensor hooks.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/cirq_interop/_cirq_to_bloq.py

"""Read Cirq gate metadata and convert it to owned register records."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register, RegisterSide
from flagquantum.core.types.signatures import Signature

from ._register_export import _register_shape
from .conversion import _cirq

if TYPE_CHECKING:
    from flagquantum.drawer.registers.register_score_data import SymbolClass


def cirq_wire_label(
    glyph: SymbolClass, attributes: Mapping[str, str | int | bool]
) -> str:
    """Translate the locked per-register qubit glyph to a Cirq label."""
    if glyph == "Circle":
        return "@" if attributes.get("filled", True) else "(0)"
    if glyph == "ModPlus":
        return "X"
    if glyph in {"TextBox", "RarrowTextBox", "LarrowTextBox"}:
        label = attributes.get("text")
        if not isinstance(label, str):
            raise ValueError("Cirq text-box glyph requires a text label")
        return label
    raise NotImplementedError(f"Cirq wire glyph {glyph!r} is unsupported")


def cirq_gate_signature(gate: object) -> Signature:
    """Derive the raw SDK contract using concrete binary through ports."""
    cirq = _cirq()
    if not isinstance(gate, cirq.Gate):
        raise TypeError("Cirq metadata requires a gate")
    shape = cirq.qid_shape(gate)
    if any(dimension != 2 for dimension in shape):
        raise ValueError("Cirq metadata requires binary quantum ports")
    width = len(shape)
    if width == 0:
        return Signature(())
    return Signature(
        (Register("q", quantum_bit_type(), (width,) if width > 1 else ()),)
    )


def cirq_gate_tensor(
    gate: object, signature: Signature | None = None
) -> NDArray[np.complex128]:
    """Return the unitary tensor on ordered output bits followed by input bits."""
    from ...simulation.tensor_network.register_tensor import register_tensor_from_matrix

    raw = cirq_gate_signature(gate)
    sig = raw if signature is None else signature
    for register in sig:
        _register_shape(register)
    cirq = _cirq()
    if not cirq.has_unitary(gate):
        raise NotImplementedError("Cirq gate tensors require a unitary gate")
    matrix = np.asarray(cirq.unitary(gate), dtype=np.complex128)
    data = register_tensor_from_matrix(matrix, sig)
    n_bits = sum(
        prod(_register_shape(register))
        for side in (sig.rights(), sig.lefts())
        for register in side
    )
    return np.asarray(data).reshape((2,) * n_bits)


def cirq_gate_wire_symbol(
    gate: object,
    signature: Signature,
    wire_register: Register,
    index: tuple[int, ...] = (),
) -> tuple[SymbolClass, dict[str, str | int | bool]]:
    """Select the source qubit label and translate it to a native glyph."""
    labels = _cirq().circuit_diagram_info(gate).wire_symbols
    offset = 0
    symbol = wire_register.name
    if index:
        symbol += "[" + ", ".join(map(str, index)) + "]"
    for register in signature:
        *shape, width = _register_shape(register)
        elements = prod(shape)
        if register == wire_register:
            item = (
                0 if elements == 1 else int(np.ravel_multi_index(index, tuple(shape)))
            )
            # The locked diagram uses the first element-count slice even for words.
            symbol = labels[offset + item]
            break
        offset += elements * width
    if symbol in ("@", "@(0)"):
        return "Circle", {"filled": symbol == "@"}
    if symbol == "X":
        return "ModPlus", {}
    if wire_register.side == RegisterSide.LEFT:
        return "RarrowTextBox", {"text": symbol}
    if wire_register.side == RegisterSide.RIGHT:
        return "LarrowTextBox", {"text": symbol}
    return "TextBox", {"text": symbol}
