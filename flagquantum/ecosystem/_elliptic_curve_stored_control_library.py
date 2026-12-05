# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Stored graph control follows Qualtran v0.7.0 Controlled(Adjoint(Controlled(ec_add))).

"""Add scalar controls to the actual stored curve graph without reordering it."""

from flagquantum.core.types.signatures import Signature

from ..compiler.registers.component_control import (
    ControlAdder,
    component_program_control_adder,
)
from ..compiler.registers.control.multi_control_component import (
    merged_pauli_control_adder,
    merged_pauli_control_program,
)
from ..compiler.registers.modular.additional_control_component import _control_calls
from ..core.ir.program import ProgramRecord
from ..core.value_math import SymbolicInt
from ._elliptic_curve_control_ports import (
    _Arithmetic,
    _ArithmeticOwner,
    _refused_control,
    curve_directional_declarations,
)


def control_stored_curve_stage(
    record: ProgramRecord,
    kind: str,
    width: SymbolicInt,
    modulus: SymbolicInt,
    window: SymbolicInt,
    *,
    control_count: int,
    arithmetic_owner: _ArithmeticOwner,
) -> ProgramRecord:
    """Preserve existing bookkeeping order and explicit source refusal roles."""
    if type(control_count) is not int or control_count < 1:
        raise ValueError("Curve control count must be a positive integer")
    if not record.functions[0].blocks:
        return _refused_control(
            "controlled_" + record.functions[0].name,
            Signature(record.functions[0].registers or ()),
        )
    if kind not in {"_ECAddStepThree", "_ECAddStepFour"} or type(width) is not int:
        raise ValueError("Missing stored controlled curve parent owner")
    used = {op.callee for op in record.functions[0].blocks[0].operations}
    owners: list[tuple[ProgramRecord, ControlAdder]] = []
    declarations: dict[str, ControlAdder] = {}
    specifications: tuple[tuple[_Arithmetic, int | None], ...] = (
        (("subtract", None),)
        if kind == "_ECAddStepFour"
        else (("subtract", 1), ("double", None), ("add", None), ("add", 1))
    )
    for arithmetic, cv in specifications:
        for direction in (False, True):
            original = arithmetic_owner(
                arithmetic, width, modulus, cv, direction, control_count
            )
            target = arithmetic_owner(
                arithmetic, width, modulus, cv, direction, control_count + 1
            )
            callback = component_program_control_adder(target)
            root = original.functions[0]
            if root.blocks:
                owners.append((original, callback))
                continue
            for actual in record.functions:
                if (
                    actual.name in used
                    and not actual.blocks
                    and actual.registers == root.registers
                    and (
                        actual.name == root.name
                        or actual.name.endswith("_" + root.name)
                    )
                ):
                    declarations[actual.name] = callback
    for actual, expected, _ in curve_directional_declarations(
        record, width, modulus, window, control_count
    ):
        role = expected.functions[0].name
        suffix = f"_window_{window}" if role.startswith("multiply") else ""
        target = _refused_control(
            f"controlled_{role}{suffix}_controls_{control_count + 1}",
            Signature(actual.registers or ()),
        )
        declarations[actual.name] = component_program_control_adder(target)
    if control_count >= 2:
        owners.append(
            (
                merged_pauli_control_program(
                    (1, 1), "x", scalar_controls=control_count - 1
                ),
                merged_pauli_control_adder(
                    (1, 1), "x", scalar_controls=control_count - 1
                ),
            )
        )
    return _control_calls(record, tuple(owners), declarations=declarations)
