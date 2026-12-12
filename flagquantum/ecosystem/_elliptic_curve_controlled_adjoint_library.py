# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Explicit graph reversal follows Qualtran v0.7.0 Adjoint(Controlled(ec_add)).

"""Reverse stored curve controls through exact arithmetic and named source roles."""

from flagquantum.core.types.signatures import Signature

from ..core.ir.program import FunctionRecord, ProgramRecord
from ..core.value_math import SymbolicInt
from ._elliptic_curve_adjoint_library import literal_curve_stage_adjoint
from ._elliptic_curve_control_ports import (
    _Arithmetic,
    _ArithmeticOwner,
    curve_directional_declarations,
)


def reverse_controlled_curve_stage(
    record: ProgramRecord,
    kind: str,
    width: SymbolicInt,
    modulus: SymbolicInt,
    window: SymbolicInt = 1,
    *,
    control_count: int = 1,
    arithmetic_owner: _ArithmeticOwner,
) -> ProgramRecord:
    """Reverse the owned controlled graph, preserving its actual call order.

    The constructor catalogue supplies this graph and its source fields.
    Named multiplication/zero roles retain their original storage metadata;
    no arbitrary same-signature declaration receives an inferred inverse.
    """
    if type(control_count) is not int or control_count < 1:
        raise ValueError("Curve control count must be a positive integer")
    root = record.functions[0]
    if not root.blocks:
        return ProgramRecord(
            (
                FunctionRecord(
                    "explicit_inverse_" + root.name,
                    (),
                    registers=tuple(Signature(root.registers or ()).adjoint()),
                ),
            ),
            physical_context=record.physical_context,
        )
    if kind not in {"_ECAddStepThree", "_ECAddStepFour"} or type(width) is not int:
        raise ValueError("Missing explicit controlled curve parent adjoint owner")
    used = {op.callee for op in root.blocks[0].operations}
    declarations: dict[str, ProgramRecord] = {}
    components: list[tuple[ProgramRecord, ProgramRecord]] = []

    def pair(original: ProgramRecord, inverse: ProgramRecord) -> None:
        owner = original.functions[0]
        if owner.blocks:
            components.append((original, inverse))
            return
        for actual in record.functions:
            if (
                actual.name in used
                and not actual.blocks
                and actual.registers == owner.registers
                and (
                    actual.name == owner.name or actual.name.endswith("_" + owner.name)
                )
            ):
                declarations[actual.name] = inverse

    specifications: tuple[tuple[_Arithmetic, int | None], ...] = (
        (("subtract", None),)
        if kind == "_ECAddStepFour"
        else (("subtract", 1), ("double", None), ("add", None), ("add", 1))
    )
    for arithmetic, cv in specifications:
        forward, inverse = (
            arithmetic_owner(arithmetic, width, modulus, cv, direction, control_count)
            for direction in (False, True)
        )
        pair(forward, inverse)
        pair(inverse, forward)

    for actual, _, opposite in curve_directional_declarations(
        record, width, modulus, window, control_count
    ):
        declarations[actual.name] = ProgramRecord(
            (
                FunctionRecord(
                    opposite,
                    (),
                    registers=tuple(Signature(actual.registers or ()).adjoint()),
                ),
            )
        )
    return literal_curve_stage_adjoint(
        record,
        width,
        modulus,
        window,
        components=tuple(components),
        declared_adjoints=declarations,
    )
