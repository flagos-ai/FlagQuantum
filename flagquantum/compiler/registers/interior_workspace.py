# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 for_testing/interior_alloc.py.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/for_testing/interior_alloc.py

"""Construct the interior allocation model and its finite typed Program."""

from __future__ import annotations

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.core.types.register_types import opaque_register_type, quantum_bit_type
from flagquantum.core.types.registers import Register
from flagquantum.core.types.signatures import Signature

from ...core.ir.program import FunctionRecord, ProgramRecord
from ...core.ir.program.register_bindings import RegisterBinding
from ...core.value_math import SymbolicInt
from .component_builder import ComponentProgramBuilder
from .component_gate_function import bit_gate_function
from .primitives.swap import swap_bit_ir


def interior_workspace_signature(width: SymbolicInt) -> Signature:
    return Signature.build(x=width, y=width)


def _word_swap(width: SymbolicInt) -> ProgramRecord:
    if not isinstance(width, int):
        return ProgramRecord(
            (
                FunctionRecord(
                    "swap_word",
                    (),
                    registers=tuple(interior_workspace_signature(width)),
                ),
            )
        )
    bit = quantum_bit_type()
    dtype = opaque_register_type(width)
    swap = bit_gate_function(
        "swap_bit",
        (Register("x", bit), Register("y", bit)),
        CircuitIR(2, swap_bit_ir(0, 1)),
    )
    builder = ComponentProgramBuilder(
        interior_workspace_signature(width),
        (swap,),
        name="swap_word",
    )
    x, y = builder.inputs["x"], builder.inputs["y"]
    assert isinstance(x, RegisterBinding) and isinstance(y, RegisterBinding)
    pairs = [
        builder.call_dict("swap_bit", {"x": left, "y": right})
        for left, right in zip(builder.split(x), builder.split(y), strict=True)
    ]
    return builder.finalize(
        {
            name: builder.join([pair[name] for pair in pairs], dtype)
            for name in ("x", "y")
        }
    )


def interior_workspace_fixture(width: SymbolicInt) -> ProgramRecord:
    """Route x into y on the clean-y input subspace; the middle word is freed."""
    dtype = opaque_register_type(width)
    signature = interior_workspace_signature(width)
    builder = ComponentProgramBuilder(signature, _word_swap(width).functions)
    middle = builder.allocate(dtype=dtype)
    first = builder.call_dict("swap_word", {"x": builder.inputs["x"], "y": middle})
    second = builder.call_dict("swap_word", {"x": first["y"], "y": builder.inputs["y"]})
    assert isinstance(second["x"], RegisterBinding)
    builder.free(second["x"])
    return builder.finalize({"x": first["x"], "y": second["y"]})
