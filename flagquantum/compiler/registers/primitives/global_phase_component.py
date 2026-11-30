# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Scalar meaning follows locked Qualtran v0.7.0 basic_gates/global_phase.py.

"""Own the existing exact scalar carrier as a registerless typed Program."""

from ....core.ir.program import (
    BlockRecord,
    FunctionRecord,
    Operation,
    ProgramRecord,
    ValueRef,
)
from ....core.ir.program.scalar import scalar_literal_error
from ....core.parameters import Parameter, ParameterExpression


def scalar_phase_program(
    angle: float | Parameter | ParameterExpression,
) -> ProgramRecord:
    """Retain a registerless scalar effect and lower on an existing carrier."""
    error = scalar_literal_error(angle)
    if error:
        raise ValueError(error)
    theta = ValueRef("entry", 0, "scalar")
    block = BlockRecord(
        "entry",
        operations=(
            Operation("constant", results=(theta,), literal=angle),
            Operation("scalar_phase", parameters=(("theta", theta),)),
        ),
        return_values=(),
    )
    return ProgramRecord((FunctionRecord("main", (block,), registers=()),))
