# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Resource calls follow locked Qualtran v0.7.0 ComplexPhaseOracle.

"""Price signed phase calls through the shared exact source classifications."""

from ...resource_analysis.qec_gate_cost import QECGateCost, query_qec_gate_cost
from ...resource_analysis.resource_generalization import (
    ControlledRotationCall,
    ControlledZPowerCall,
    PhaseCall,
    PredicateControlledCall,
)


def source_signed_phase_cost(precision: int) -> QECGateCost:
    """Retain S/T control shims and the source tiny-angle Clifford tolerance.

    These are declared categories, not a count of emitted phase primitives.
    Every magnitude digit retains its two source calls, including digits whose
    leaf classification changes from rotation to Clifford near zero.
    """
    if type(precision) is not int or precision < 0:
        raise ValueError("Signed phase cost requires nonnegative integer precision")
    total = QECGateCost()
    for index in range(precision):
        exponent = 1 / 2 ** (1 + index)
        positive: ControlledRotationCall | ControlledZPowerCall
        if index < 2:
            positive = ControlledRotationCall(
                PhaseCall("s" if index == 0 else "t"), (1,)
            )
        else:
            positive = ControlledZPowerCall(exponent)
        total = total.plus(
            query_qec_gate_cost(PredicateControlledCall(positive, (0,))), 1
        ).plus(query_qec_gate_cost(ControlledZPowerCall(-exponent)), 1)
    return total
