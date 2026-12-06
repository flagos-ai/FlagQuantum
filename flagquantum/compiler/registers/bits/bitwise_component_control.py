# Copyright 2023 Google LLC
# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 Controlled, bitwise XorK/BitwiseNot,
# Toffoli.get_ctrl_system and ControlledViaAnd.get_ctrl_system.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/arithmetic/bitwise.py

"""Share literal bitwise control propagation across arithmetic consumers."""

from dataclasses import replace
from functools import partial
from typing import Literal

import numpy as np

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register, RegisterSide, RegisterType

from ....core.ir.program import FunctionRecord, ProgramRecord
from ..component_builder import BindingCollection, ComponentProgramBuilder
from ..component_control import ControlAdder, control_component_hierarchy
from ..component_definition_match import (
    component_definition_matcher,
)
from ..component_gate_function import bit_gate_function
from ..control.component_bookkeeping import bookkeeping_scalar_control_adder
from ..control.multi_control_component import (
    merged_pauli_control_adder,
    merged_pauli_control_program,
)
from .bitwise_component import bitwise_word_program


def _preserve_control(
    builder: ComponentProgramBuilder,
    control: BindingCollection,
    values: dict[str, BindingCollection],
    *,
    callee: str,
) -> tuple[BindingCollection, tuple[BindingCollection, ...]]:
    return control, tuple(builder.call_dict(callee, values).values())


def _controlled_x(
    builder: ComponentProgramBuilder,
    control: BindingCollection,
    values: dict[str, BindingCollection],
) -> tuple[BindingCollection, tuple[BindingCollection, ...]]:
    outputs = builder.call_dict(
        "bitwise_controlled_x", {"ctrl": control, "target": values["q"]}
    )
    return outputs["ctrl"], (outputs["target"],)


def _controlled_cx(
    builder: ComponentProgramBuilder,
    control: BindingCollection,
    values: dict[str, BindingCollection],
) -> tuple[BindingCollection, tuple[BindingCollection, ...]]:
    controls, target = builder.call_tuple(
        "bitwise_toffoli",
        {"ctrl": np.array([control, values["ctrl"]]), "target": values["target"]},
    )
    assert isinstance(controls, np.ndarray)
    return controls[0], (controls[1], target)


def _toffoli_function() -> FunctionRecord:
    bit = quantum_bit_type()
    return bit_gate_function(
        "bitwise_toffoli",
        (Register("ctrl", bit, (2,)), Register("target", bit)),
        CircuitIR(3, (Instruction("ccx", (0, 1, 2)),)),
    )


def _controlled_toffoli(
    builder: ComponentProgramBuilder,
    control: BindingCollection,
    values: dict[str, BindingCollection],
) -> tuple[BindingCollection, tuple[BindingCollection, ...]]:
    """Use Toffoli.get_ctrl_system's merged scalar/array X predicate literally."""
    outputs = builder.call_program(
        merged_pauli_control_program((1, 1), "x"),
        {"ctrl1": control, "ctrl2": values["ctrl"], "q": values["target"]},
    )
    return outputs["ctrl1"], (outputs["ctrl2"], outputs["q"])


def nested_controlled_xor_constant_program(
    dtype: RegisterType, pattern: int, *, control_count: int = 2
) -> ProgramRecord:
    """Retain distinct positive scalar controls on the source XOR loader.

    Source nested Controlled retains the inner Split/XOR/Join calls and turns
    each loaded CNOT into an atomic Toffoli. This is distinct from a grouped
    predicate that first computes a shared conjunction into private work.
    Further controls retain the exact merged-predicate callback per loaded bit.
    """
    if type(control_count) is not int or control_count < 2:
        raise ValueError("Nested XOR loading requires at least two positive controls")
    return controlled_bitwise_word_program(
        dtype, "xor_constant", pattern=pattern, control_count=control_count
    )


def _further_bitwise_control(
    record: ProgramRecord, count: int, *, from_cnot: bool
) -> ProgramRecord:
    from ..comparison._component_gates import comparison_bit_functions

    x, cx = comparison_bit_functions()
    adders: dict[str, ControlAdder] = {}
    match_definition = component_definition_matcher(record)
    for function in record.functions:
        for original, callback in (
            (x, _controlled_x),
            (cx, _controlled_cx),
            (_toffoli_function(), _controlled_toffoli),
        ):
            if function.registers == original.registers and match_definition(
                function.name, ProgramRecord((original,))
            ):
                adders[function.name] = callback
                break
    prefix = count - (2 if from_cnot else 3)
    if prefix > 0:
        previous = merged_pauli_control_program((1, 1), "x", scalar_controls=prefix)
        merged_callback = merged_pauli_control_adder(
            (1, 1), "x", scalar_controls=prefix
        )
        for function in record.functions:
            if function.registers == previous.functions[
                0
            ].registers and match_definition(function.name, previous):
                adders[function.name] = merged_callback
    for function in record.functions:
        if (
            function.registers is not None
            and any(
                register.side != RegisterSide.THRU for register in function.registers
            )
            and all(
                operation.opcode
                in {
                    "split_register",
                    "join_register",
                    "allocate_register",
                    "free_register",
                }
                for block in function.blocks
                for operation in block.operations
            )
        ):
            adders[function.name] = bookkeeping_scalar_control_adder(function)
    if not any(function.name == "bitwise_toffoli" for function in record.functions):
        record = replace(record, functions=(*record.functions, _toffoli_function()))
    return control_component_hierarchy(record, adders)


def controlled_bitwise_word_program(
    dtype: RegisterType,
    operation: Literal["bitwise_not", "xor_constant", "xor"],
    *,
    pattern: int | None = None,
    control_count: int = 1,
) -> ProgramRecord:
    """Control complement, encoded XOR or two-word XOR through actual child calls."""
    if type(control_count) is not int or control_count < 1:
        raise ValueError("Bitwise control count must be a positive integer")
    if control_count > 1:
        return _further_bitwise_control(
            controlled_bitwise_word_program(
                dtype, operation, pattern=pattern, control_count=control_count - 1
            ),
            control_count,
            from_cnot=operation == "xor",
        )
    record = bitwise_word_program(dtype, operation, pattern=pattern)
    bit = quantum_bit_type()
    cx = bit_gate_function(
        "bitwise_controlled_x",
        (Register("ctrl", bit), Register("target", bit)),
        CircuitIR(2, (Instruction("cx", (0, 1)),)),
    )
    if operation == "xor":
        cx = _toffoli_function()
    adders: dict[str, ControlAdder] = {}
    for function in record.functions:
        assert function.registers is not None
        if function.name.endswith("bitwise_x"):
            adders[function.name] = _controlled_x
        elif function.name.endswith("bitwise_cx"):
            adders[function.name] = _controlled_cx
        elif any(register.side != RegisterSide.THRU for register in function.registers):
            adders[function.name] = partial(_preserve_control, callee=function.name)
    return control_component_hierarchy(
        replace(record, functions=(*record.functions, cx)), adders
    )
