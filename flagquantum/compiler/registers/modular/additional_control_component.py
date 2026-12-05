# Copyright 2023-2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 Controlled modular addition/subtraction.
# https://github.com/quantumlib/Qualtran/tree/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/mod_arithmetic

"""Retain source control specializations across modular arithmetic calls."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from flagquantum.core.types.register_types import (
    montgomery_register_type,
    quantum_bit_type,
    unsigned_register_type,
)
from flagquantum.core.types.registers import RegisterType
from flagquantum.core.types.signatures import Signature

from ....core.ir.program import FunctionRecord, ProgramRecord
from ....core.ir.program.register_verifier import executable_register_width
from ..arithmetic.addition_component import addition_component_program
from ..arithmetic.additional_inverse_control_component import (
    additional_inverse_controlled_addition_program,
    controlled_inverse_addition_program,
)
from ..arithmetic.constant_addition_component import constant_addition_program
from ..arithmetic.controlled_addition_component import controlled_addition_program
from ..arithmetic.nested_controlled_constant_component import (
    nested_controlled_constant_addition_program,
)
from ..arithmetic.specialized_controlled_addition_component import (
    specialized_controlled_addition_program,
)
from ..bits.bitwise_component import bitwise_word_program
from ..bits.bitwise_component_control import (
    _controlled_cx,
    _controlled_toffoli,
    _controlled_x,
    _toffoli_function,
    controlled_bitwise_word_program,
)
from ..comparison._component_gates import comparison_bit_functions
from ..comparison.controlled_component import controlled_greater_program
from ..comparison.controlled_linear_component import (
    controlled_linear_greater_program,
    nested_controlled_greater_program,
)
from ..comparison.linear_component import linear_greater_program
from ..component_builder import BindingCollection, ComponentProgramBuilder
from ..component_control import (
    ControlAdder,
    component_program_control_adder,
    control_component_program,
    quantum_control_signature,
)
from ..component_definition_match import (
    component_definition_matcher,
)
from ..control.component_bookkeeping import bookkeeping_scalar_control_adder
from ..control.multi_control_component import (
    merged_pauli_control_adder,
    merged_pauli_control_program,
)
from .controlled_modular_addition_component import controlled_modular_addition_program
from .controlled_modular_subtraction_component import (
    controlled_modular_subtraction_program,
)
from .modular_addition_component import modular_addition_program
from .modular_subtraction_component import modular_subtraction_program


def _specialized_addition_adder(program: ProgramRecord) -> ControlAdder:
    def add(
        builder: ComponentProgramBuilder,
        control: BindingCollection,
        values: dict[str, BindingCollection],
    ) -> tuple[BindingCollection, tuple[BindingCollection, ...]]:
        outputs = builder.call_program(
            program,
            {
                "ctrl": np.array([control, values["ctrl"]], dtype=object),
                "a": values["a"],
                "b": values["b"],
            },
        )
        controls = np.asarray(outputs["ctrl"])
        return controls[0], (controls[1], outputs["a"], outputs["b"])

    return add


def _control_calls(
    record: ProgramRecord,
    owners: tuple[tuple[ProgramRecord, ControlAdder], ...],
    *,
    declarations: Mapping[str, ControlAdder] | None = None,
    control_count: int = 1,
) -> ProgramRecord:
    x_gate, cx_gate = comparison_bit_functions()
    functions = {function.name: function for function in record.functions}
    adders: dict[str, ControlAdder] = dict(declarations or {})
    match_definition = component_definition_matcher(record)
    merged = (
        merged_pauli_control_program((1, 1), "x", scalar_controls=control_count - 3)
        if control_count > 3
        else None
    )
    if any(name not in functions or functions[name].blocks for name in adders):
        raise ValueError("Explicit unresolved control owners require declared callees")
    for operation in record.functions[0].blocks[0].operations:
        assert operation.callee is not None
        name = operation.callee
        if name in adders:
            continue
        # Unequal ports disprove literal equality; equal ports still require the full body proof.
        selected = next(
            (
                callback
                for original, callback in owners
                if functions[name].registers == original.functions[0].registers
                and match_definition(name, original)
            ),
            None,
        )
        if selected is not None:
            adders[name] = selected
        elif (
            merged is not None
            and functions[name].registers == merged.functions[0].registers
            and match_definition(name, merged)
        ):
            adders[name] = merged_pauli_control_adder(
                (1, 1), "x", scalar_controls=control_count - 3
            )
        elif functions[name].registers == x_gate.registers and match_definition(
            name, ProgramRecord((x_gate,))
        ):
            adders[name] = _controlled_x
        elif functions[name].registers == cx_gate.registers and match_definition(
            name, ProgramRecord((cx_gate,))
        ):
            adders[name] = _controlled_cx
        elif functions[
            name
        ].registers == _toffoli_function().registers and match_definition(
            name, ProgramRecord((_toffoli_function(),))
        ):
            adders[name] = _controlled_toffoli
        else:
            adders[name] = bookkeeping_scalar_control_adder(functions[name])
    return control_component_program(
        replace(
            record,
            functions=(
                *record.functions,
                *(
                    (replace(cx_gate, name="bitwise_controlled_x"),)
                    if "bitwise_controlled_x" not in functions
                    else ()
                ),
                *(
                    (_toffoli_function(),)
                    if _controlled_cx in adders.values()
                    and _toffoli_function().name not in functions
                    else ()
                ),
            ),
        ),
        adders,
        entry=record.functions[0].name,
    )


def _modular_addition_control_dependencies(
    dtype: RegisterType,
    *,
    control_value: int | None = None,
    adjoint: bool = False,
    control_count: int = 1,
) -> tuple[
    RegisterType,
    RegisterType,
    ProgramRecord,
    ControlAdder,
    ProgramRecord,
    ProgramRecord,
]:
    """Reuse exact arithmetic control specializations independently of modulus."""
    if control_count > 1:
        return _repeated_modular_addition_dependencies(
            dtype,
            control_value=control_value,
            adjoint=adjoint,
            control_count=control_count,
        )
    width = executable_register_width(dtype)
    if control_value is None:
        word, wide = montgomery_register_type(width), montgomery_register_type(
            width + 1
        )
        addition = addition_component_program(
            width + 1, left_dtype=wide, right_dtype=wide, adjoint=adjoint
        )
        controlled_add = component_program_control_adder(
            controlled_inverse_addition_program(wide, wide)
            if adjoint
            else controlled_addition_program(wide, wide)
        )
        comparison = linear_greater_program(width, adjoint=adjoint)
        controlled_compare = controlled_linear_greater_program(width, adjoint=adjoint)
    else:
        word, wide = unsigned_register_type(width), unsigned_register_type(width + 1)
        addition = controlled_addition_program(
            word, wide, control_value=control_value, adjoint=adjoint
        )
        controlled_add = (
            component_program_control_adder(
                additional_inverse_controlled_addition_program(
                    word, wide, control_value=control_value
                )
            )
            if adjoint
            else _specialized_addition_adder(
                specialized_controlled_addition_program(
                    word, wide, values=(1, control_value)
                )
            )
        )
        comparison = controlled_greater_program(
            word, control_value=control_value, adjoint=adjoint
        )
        controlled_compare = nested_controlled_greater_program(
            word, control_value=control_value, adjoint=adjoint
        )
    return word, wide, addition, controlled_add, comparison, controlled_compare


def additional_modular_addition_program(
    dtype: RegisterType,
    modulus: int,
    *,
    control_value: int | None = None,
    adjoint: bool = False,
    control_count: int = 1,
) -> ProgramRecord:
    """Add one positive scalar control to ModAdd or CModAdd and its inverse.

    None selects ordinary ModAdd and requires its exact Montgomery descriptor.
    Zero/one selects the original CModAdd polarity. Words remain MSB first;
    bookkeeping, Add-to-CAdd and three-call CAdd reduction follow source owners.
    Actual source-refused controlled comparator leaves remain unbound.
    """
    width = executable_register_width(dtype)
    if type(control_count) is not int or control_count < 1:
        raise ValueError("Modular addition control count must be a positive integer")
    if control_count > 1:
        return _repeated_modular_addition_program(
            dtype,
            modulus,
            control_value=control_value,
            adjoint=adjoint,
            control_count=control_count,
        )
    if control_value is None:
        if dtype != montgomery_register_type(width, modulus):
            raise ValueError(
                "Ordinary ModAdd requires its source Montgomery descriptor"
            )
        record = modular_addition_program(width, modulus, adjoint=adjoint)
    else:
        record = controlled_modular_addition_program(
            dtype, modulus, control_value=control_value, adjoint=adjoint
        )
    word, wide, addition, controlled_add, comparison, controlled_compare = (
        _modular_addition_control_dependencies(
            dtype, control_value=control_value, adjoint=adjoint
        )
    )
    pattern = (-modulus) % (1 << (width + 1))
    owners = (
        (addition, controlled_add),
        (comparison, component_program_control_adder(controlled_compare)),
        (
            constant_addition_program(wide, pattern, adjoint=adjoint),
            component_program_control_adder(
                constant_addition_program(
                    wide, pattern, adjoint=adjoint, control_value=1
                )
            ),
        ),
        (
            constant_addition_program(word, modulus, adjoint=adjoint, control_value=1),
            component_program_control_adder(
                nested_controlled_constant_addition_program(
                    word, modulus, adjoint=adjoint
                )
            ),
        ),
    )
    return _control_calls(record, owners)


def _repeated_modular_addition_program(
    dtype: RegisterType,
    modulus: int,
    *,
    control_value: int | None,
    adjoint: bool,
    control_count: int,
) -> ProgramRecord:
    """Retain repeated available modular roots without inventing CAdd callbacks."""
    if not adjoint and (control_value is not None or control_count > 2):
        raise ValueError(
            "The original nested forward CAdd array control is unavailable"
        )
    previous = additional_modular_addition_program(
        dtype,
        modulus,
        control_value=control_value,
        adjoint=adjoint,
        control_count=control_count - 1,
    )
    word, wide, addition, next_add, comparison, next_compare = (
        _modular_addition_control_dependencies(
            dtype,
            control_value=control_value,
            adjoint=adjoint,
            control_count=control_count,
        )
    )

    def constant(word: RegisterType, value: int, count: int) -> ProgramRecord:
        if count == 1:
            return constant_addition_program(
                word, value, adjoint=adjoint, control_value=1
            )
        return nested_controlled_constant_addition_program(
            word, value, adjoint=adjoint, control_count=count
        )

    width = executable_register_width(dtype)
    pattern = (-modulus) % (1 << (width + 1))
    return _control_calls(
        previous,
        (
            (addition, next_add),
            (comparison, component_program_control_adder(next_compare)),
            (
                constant(wide, pattern, control_count - 1),
                component_program_control_adder(constant(wide, pattern, control_count)),
            ),
            (
                constant(word, modulus, control_count),
                component_program_control_adder(
                    constant(word, modulus, control_count + 1)
                ),
            ),
        ),
        control_count=control_count,
    )


def _repeated_modular_addition_dependencies(
    dtype: RegisterType,
    *,
    control_value: int | None,
    adjoint: bool,
    control_count: int,
) -> tuple[
    RegisterType,
    RegisterType,
    ProgramRecord,
    ControlAdder,
    ProgramRecord,
    ProgramRecord,
]:
    """Share literal repeated arithmetic callbacks across concrete and symbolic moduli."""
    if not adjoint and (control_value is not None or control_count > 2):
        raise ValueError(
            "The original nested forward CAdd array control is unavailable"
        )
    width = executable_register_width(dtype)
    if control_value is None:
        word, wide = montgomery_register_type(width), montgomery_register_type(
            width + 1
        )
        if adjoint:
            addition = controlled_inverse_addition_program(
                wide, wide, control_count=control_count - 1
            )
            next_add = component_program_control_adder(
                controlled_inverse_addition_program(
                    wide, wide, control_count=control_count
                )
            )
        else:
            addition = controlled_addition_program(wide, wide)
            next_add = _specialized_addition_adder(
                specialized_controlled_addition_program(wide, wide, values=(1, 1))
            )
        comparison = controlled_linear_greater_program(
            width, adjoint=adjoint, control_count=control_count - 1
        )
        next_compare = controlled_linear_greater_program(
            width, adjoint=adjoint, control_count=control_count
        )
    else:
        word, wide = unsigned_register_type(width), unsigned_register_type(width + 1)
        addition = additional_inverse_controlled_addition_program(
            word, wide, control_value=control_value, control_count=control_count - 1
        )
        next_add = component_program_control_adder(
            additional_inverse_controlled_addition_program(
                word, wide, control_value=control_value, control_count=control_count
            )
        )
        comparison = nested_controlled_greater_program(
            word,
            control_value=control_value,
            adjoint=True,
            control_count=control_count - 1,
        )
        next_compare = nested_controlled_greater_program(
            word, control_value=control_value, adjoint=True, control_count=control_count
        )

    return word, wide, addition, next_add, comparison, next_compare


def additional_modular_subtraction_program(
    dtype: RegisterType,
    modulus: int,
    *,
    control_value: int | None = None,
    adjoint: bool = False,
    control_count: int = 1,
) -> ProgramRecord:
    """Control the five source complement/load/subtract/unload calls literally.

    The optional inner control selects CModSub and retains its original polarity.
    An exact inverse reverses the same shell and uses the exact modular-addition
    inverse. Source-refused descendants are retained only at their actual leaves.
    """
    if type(adjoint) is not bool:
        raise ValueError("Modular subtraction direction must be Boolean")
    if type(control_count) is not int or control_count < 1:
        raise ValueError("Modular subtraction control count must be a positive integer")
    if control_count > 1:
        return _repeated_modular_subtraction_program(
            dtype,
            modulus,
            control_value=control_value,
            adjoint=adjoint,
            control_count=control_count,
        )
    width = executable_register_width(dtype)
    record = (
        modular_subtraction_program(dtype, modulus, adjoint=adjoint)
        if control_value is None
        else controlled_modular_subtraction_program(
            dtype, modulus, control_value=control_value, adjoint=adjoint
        )
    )
    load = constant_addition_program(dtype, modulus + 1)
    unload = constant_addition_program(dtype, modulus + 1, adjoint=True)
    complement = bitwise_word_program(dtype, "bitwise_not")
    addition = (
        modular_addition_program(width, modulus)
        if control_value is None
        else controlled_modular_addition_program(
            dtype, modulus, control_value=control_value
        )
    )
    inverse_addition = (
        modular_addition_program(width, modulus, adjoint=True)
        if control_value is None
        else controlled_modular_addition_program(
            dtype, modulus, control_value=control_value, adjoint=True
        )
    )
    addition_dtype = (
        montgomery_register_type(width, modulus) if control_value is None else dtype
    )
    return _control_calls(
        record,
        (
            (
                complement,
                component_program_control_adder(
                    controlled_bitwise_word_program(dtype, "bitwise_not")
                ),
            ),
            (
                load,
                component_program_control_adder(
                    constant_addition_program(dtype, modulus + 1, control_value=1)
                ),
            ),
            (
                unload,
                component_program_control_adder(
                    constant_addition_program(
                        dtype, modulus + 1, control_value=1, adjoint=True
                    )
                ),
            ),
            (
                inverse_addition if adjoint else addition,
                component_program_control_adder(
                    additional_modular_addition_program(
                        addition_dtype,
                        modulus,
                        control_value=control_value,
                        adjoint=adjoint,
                    )
                ),
            ),
        ),
    )


def _repeated_modular_subtraction_program(
    dtype: RegisterType,
    modulus: int,
    *,
    control_value: int | None,
    adjoint: bool,
    control_count: int,
) -> ProgramRecord:
    """Preserve five-call shells, retaining the actual refused forward child."""
    previous = additional_modular_subtraction_program(
        dtype,
        modulus,
        control_value=control_value,
        adjoint=adjoint,
        control_count=control_count - 1,
    )
    addition_dtype = (
        montgomery_register_type(executable_register_width(dtype), modulus)
        if control_value is None
        else dtype
    )
    available = (
        min(control_count - 1, 2 if control_value is None else 1)
        if not adjoint
        else control_count - 1
    )
    addition = additional_modular_addition_program(
        addition_dtype,
        modulus,
        control_value=control_value,
        adjoint=adjoint,
        control_count=available,
    )
    for _ in range(control_count - 1 - available):
        addition = _refused_modular_addition_control(addition)
    if not adjoint and control_count > (2 if control_value is None else 1):
        controlled_addition = _refused_modular_addition_control(addition)
    else:
        controlled_addition = additional_modular_addition_program(
            addition_dtype,
            modulus,
            control_value=control_value,
            adjoint=adjoint,
            control_count=control_count,
        )
    owners = [(addition, component_program_control_adder(controlled_addition))]
    owners.append(
        (
            controlled_bitwise_word_program(
                dtype, "bitwise_not", control_count=control_count - 1
            ),
            component_program_control_adder(
                controlled_bitwise_word_program(
                    dtype, "bitwise_not", control_count=control_count
                )
            ),
        )
    )
    for inverse in (False, True):
        load = (
            constant_addition_program(
                dtype, modulus + 1, control_value=1, adjoint=inverse
            )
            if control_count == 2
            else nested_controlled_constant_addition_program(
                dtype, modulus + 1, control_count=control_count - 1, adjoint=inverse
            )
        )
        controlled_load = nested_controlled_constant_addition_program(
            dtype, modulus + 1, control_count=control_count, adjoint=inverse
        )
        owners.append((load, component_program_control_adder(controlled_load)))
    return _control_calls(previous, tuple(owners), control_count=control_count)


def _refused_modular_addition_control(addition: ProgramRecord) -> ProgramRecord:
    """Retain only a known nested forward Add child's original control refusal."""
    registers = addition.functions[0].registers
    assert registers is not None
    signature = quantum_control_signature(
        Signature(registers), ((quantum_bit_type(), ()),)
    )
    return ProgramRecord(
        (
            FunctionRecord(
                "unavailable_nested_forward_modular_addition",
                (),
                registers=tuple(signature),
            ),
        )
    )
