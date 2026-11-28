# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Source port contracts follow Qualtran v0.7.0 ecc/ec_add.py.

"""Own curve-stage port selection and explicitly refused control declarations."""

from ..algorithms.primitives.elliptic_curve_addition_cleanup import (
    addition_cleanup_signature,
)
from ..algorithms.primitives.elliptic_curve_addition_coordinates import (
    addition_coordinates_signature,
)
from ..algorithms.primitives.elliptic_curve_addition_finish import (
    addition_finish_signature,
)
from ..algorithms.primitives.elliptic_curve_addition_flags import (
    addition_flags_signature,
)
from ..algorithms.primitives.elliptic_curve_addition_products import (
    addition_products_signature,
)
from ..algorithms.primitives.elliptic_curve_addition_slope import (
    addition_slope_signature,
)
from ..compiler.registers.component_control import quantum_control_signature
from ..core.ir.program import FunctionRecord, ProgramRecord
from ..core.ir.program.register_types import quantum_bit_type
from ..core.ir.program.signatures import Signature

_KINDS = (
    "_ECAddStepOne",
    "_ECAddStepTwo",
    "_ECAddStepThree",
    "_ECAddStepFour",
    "_ECAddStepFive",
    "_ECAddStepSix",
)
_SIGNATURES = {
    kind: signature
    for kind, signature in zip(
        _KINDS,
        (
            addition_flags_signature,
            addition_slope_signature,
            addition_coordinates_signature,
            addition_products_signature,
            addition_cleanup_signature,
            addition_finish_signature,
        ),
        strict=True,
    )
}


def _refused_control(
    name: str, signature: Signature, *, control_count: int = 1
) -> ProgramRecord:
    """Declare a caller-identified source refusal, with no inferred action or cost."""
    if type(control_count) is not int or control_count < 1:
        raise ValueError("Curve control count must be a positive integer")
    for _ in range(control_count):
        signature = quantum_control_signature(signature, ((quantum_bit_type(), ()),))
    return ProgramRecord((FunctionRecord(name, (), registers=tuple(signature)),))
