# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 Power.build_composite_bloq.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/basic_gates/power.py

"""Repeat an owned register component through the existing call builder."""

from flagquantum.core.types.registers import RegisterSide
from flagquantum.core.types.signatures import Signature

from ...core.ir.program import FunctionRecord, ProgramRecord
from ...core.operator_schema import MAX_POWER_REPEATS
from .component_builder import ComponentProgramBuilder


def binary_power_program(child: ProgramRecord, exponent: int) -> ProgramRecord:
    """Store a power of two as exact pairs of calls with shared dependencies.

    This internal composition does not change the direct Power admission limit.
    Physical binding still expands every occurrence and keeps private lifetimes
    distinct. No matrix powering, angle fusion or resource-model substitution
    takes place. Caller-owned THRU ports retain their types and order.
    """
    if type(exponent) is not int or exponent < 0:
        raise ValueError("Binary power requires a nonnegative integer exponent")
    if (
        not child.functions
        or child.functions[0].registers is None
        or any(
            register.side != RegisterSide.THRU
            for register in child.functions[0].registers
        )
    ):
        raise ValueError("Binary power requires a typed THRU component")
    result = child
    for _ in range(exponent):
        builder = ComponentProgramBuilder(Signature(child.functions[0].registers))
        entry = builder.import_program(result, entry=result.functions[0].name)
        state = builder.inputs
        for _ in range(2):
            state = builder.call_dict(entry, state)
        result = builder.finalize(state)
    return result


def power_word_program(
    child: FunctionRecord,
    repetitions: int,
    *,
    definitions: tuple[FunctionRecord, ...] = (),
) -> ProgramRecord:
    """Thread all named in-place child outputs into its next call.

    The child and its definitions carry the actual register and workspace
    contracts. Use the resource graph owner for symbolic multiplicity.
    """
    if child.registers is None or any(
        register.side != RegisterSide.THRU for register in child.registers
    ):
        raise ValueError("Power requires a typed child with only THRU registers")
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("Power requires a positive integer repetition count")
    if repetitions > MAX_POWER_REPEATS:
        raise ValueError(f"Power exceeds {MAX_POWER_REPEATS} repeated calls")

    builder = ComponentProgramBuilder(Signature(child.registers), (child, *definitions))
    bindings = builder.inputs
    for _ in range(repetitions):
        bindings = builder.call_dict(child.name, bindings)
    return builder.finalize(bindings)
