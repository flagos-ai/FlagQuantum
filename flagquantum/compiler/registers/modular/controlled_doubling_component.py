# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 Controlled(ModDbl).build_composite_bloq.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/_infra/controlled.py

"""Preserve literal control propagation, including the source layout limitation."""

from dataclasses import replace

from flagquantum.core.types.register_types import (
    signed_register_type,
    unsigned_register_type,
)
from flagquantum.core.types.registers import RegisterType

from ....core.ir.program import ProgramRecord
from ....core.ir.program.register_verifier import executable_register_width
from ..arithmetic.constant_addition_component import constant_addition_program
from ..arithmetic.nested_controlled_constant_component import (
    nested_controlled_constant_addition_program,
)
from ..bits.bitwise_component_control import (
    _controlled_cx,
    _controlled_toffoli,
    _controlled_x,
    _toffoli_function,
)
from ..comparison._component_gates import comparison_bit_functions
from ..component_control import (
    ControlAdder,
    component_program_control_adder,
    control_component_program,
)
from ..component_definition_match import (
    component_definition_matcher,
)
from ..control.component_bookkeeping import bookkeeping_scalar_control_adder
from ..control.multi_control_component import (
    merged_pauli_control_adder,
    merged_pauli_control_program,
)
from .modular_doubling_component import modular_doubling_program


def controlled_modular_doubling_program(
    dtype: RegisterType, modulus: int, *, adjoint: bool = False, control_count: int = 1
) -> ProgramRecord:
    """Thread distinct positive scalar controls through the fifteen source calls.

    The data word is MSB first. Bookkeeping remains unconditional, as in the
    source protocol. Consequently the inactive sector is not generally an
    identity: output rebinding can move data or release dirty work. This is a
    literal source decomposition, not a corrected controlled doubling operator.
    Both arithmetic children retain their exact forward or inverse owners.
    """
    if type(control_count) is not int or control_count < 1:
        raise ValueError("Doubling control count must be a positive integer")
    record = (
        modular_doubling_program(dtype, modulus, adjoint=adjoint)
        if control_count == 1
        else controlled_modular_doubling_program(
            dtype, modulus, adjoint=adjoint, control_count=control_count - 1
        )
    )
    width = executable_register_width(dtype)
    signed = signed_register_type(width + 2)
    unsigned = unsigned_register_type(width + 1)
    pattern = (-modulus) % (1 << (width + 2))

    def constant(word: RegisterType, value: int, count: int) -> ProgramRecord:
        if count < 2:
            return constant_addition_program(
                word, value, adjoint=adjoint, control_value=1 if count else None
            )
        return nested_controlled_constant_addition_program(
            word, value, adjoint=adjoint, control_count=count
        )

    templates: tuple[tuple[ProgramRecord, ProgramRecord | ControlAdder], ...] = (
        (
            constant(signed, pattern, control_count - 1),
            constant(signed, pattern, control_count),
        ),
        (
            constant(unsigned, modulus, control_count),
            constant(unsigned, modulus, control_count + 1),
        ),
        *(
            (
                merged_pauli_control_program((1, 1), "x", scalar_controls=prefix),
                merged_pauli_control_adder((1, 1), "x", scalar_controls=prefix),
            )
            for prefix in range(max(1, control_count - 3), control_count - 1)
        ),
    )
    x_gate, cx_gate = comparison_bit_functions()
    gates = {
        x_gate: _controlled_x,
        cx_gate: _controlled_cx,
        _toffoli_function(): _controlled_toffoli,
    }
    functions = {function.name: function for function in record.functions}
    adders: dict[str, ControlAdder] = {}
    match_definition = component_definition_matcher(record)
    for operation in record.functions[0].blocks[0].operations:
        assert operation.callee is not None
        name = operation.callee
        if name in adders:
            continue
        for original, controlled in templates:
            if functions[name].registers == original.functions[
                0
            ].registers and match_definition(name, original):
                adders[name] = (
                    component_program_control_adder(controlled)
                    if isinstance(controlled, ProgramRecord)
                    else controlled
                )
                break
        else:
            for gate, adder in gates.items():
                if functions[name].registers == gate.registers and match_definition(
                    name, ProgramRecord((gate,))
                ):
                    adders[name] = adder
                    break
            else:
                adders[name] = bookkeeping_scalar_control_adder(functions[name])
    return control_component_program(
        replace(
            record,
            functions=(
                *record.functions,
                *(
                    function
                    for function in (
                        replace(cx_gate, name="bitwise_controlled_x"),
                        _toffoli_function(),
                    )
                    if function.name not in functions
                ),
            ),
        ),
        adders,
    )
