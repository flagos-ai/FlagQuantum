# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Source port contracts follow Qualtran v0.7.0 ecc/ec_add.py.

"""Own curve-stage port selection and explicitly refused control declarations."""

from collections.abc import Callable
from typing import Literal

from flagquantum.algorithms.cryptography.elliptic_curve_addition_cleanup import (
    addition_cleanup_signature,
)
from flagquantum.algorithms.cryptography.elliptic_curve_addition_coordinates import (
    addition_coordinates_signature,
)
from flagquantum.algorithms.cryptography.elliptic_curve_addition_finish import (
    addition_finish_signature,
)
from flagquantum.algorithms.cryptography.elliptic_curve_addition_flags import (
    addition_flags_signature,
)
from flagquantum.algorithms.cryptography.elliptic_curve_addition_products import (
    addition_products_signature,
)
from flagquantum.algorithms.cryptography.elliptic_curve_addition_slope import (
    addition_slope_signature,
)
from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.signatures import Signature
from flagquantum.ecosystem.legacy.basis_vector_factories import basis_vector_factories

from ..compiler.formats.montgomery_port_views import source_modulus_omission
from ..compiler.registers.component_control import quantum_control_signature
from ..compiler.registers.modular.montgomery_signature import (
    montgomery_product_signature,
)
from ..core.ir.program import FunctionRecord, ProgramRecord
from ..core.value_math import SymbolicInt

_Arithmetic = Literal["add", "subtract", "double"]
_ArithmeticOwner = Callable[
    [_Arithmetic, int, SymbolicInt, int | None, bool, int], ProgramRecord
]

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


def curve_directional_declarations(
    record: ProgramRecord,
    width: int,
    modulus: SymbolicInt,
    window: SymbolicInt,
    control_count: int,
) -> tuple[tuple[FunctionRecord, ProgramRecord, str], ...]:
    """Select only named constructor roles, checking full storage and history.

    The original codec's optional Montgomery-modulus omission is the sole
    allowed view difference. Equal signatures never identify an unknown role.
    """
    used = {op.callee for op in record.functions[0].blocks[0].operations}
    roles: list[tuple[tuple[str, ...], ProgramRecord, str]] = []
    for direction, role, opposite in (
        (False, "multiply", "multiply_inverse"),
        (True, "multiply_inverse", "multiply"),
    ):
        expected = _refused_control(
            role,
            montgomery_product_signature(width, window, modulus, adjoint=direction),
            control_count=control_count,
        )
        roles.append(
            (
                (
                    "controlled_" * control_count + f"{role}_window_{window}",
                    f"controlled_{role}_window_{window}_controls_{control_count}",
                ),
                expected,
                f"controlled_{opposite}_window_{window}_controls_{control_count}",
            )
        )
    basis = basis_vector_factories()
    for role, source_kind, opposite in (
        ("zero", "IntState", "zero_effect"),
        ("zero_effect", "IntEffect", "zero"),
    ):
        value = basis["qualtran.bloqs.basic_gates.z_basis." + source_kind](
            role, None, {"bitsize": width, "val": 0}
        )
        owner = value.functions[0] if isinstance(value, ProgramRecord) else value
        roles.append(
            (
                (
                    "controlled_" * control_count + role,
                    f"controlled_{role}_controls_{control_count}",
                ),
                _refused_control(
                    role,
                    Signature(owner.registers or ()),
                    control_count=control_count,
                ),
                f"controlled_{opposite}_controls_{control_count}",
            )
        )
    matches: list[tuple[FunctionRecord, ProgramRecord, str]] = []
    for actual in record.functions:
        if actual.name not in used or actual.blocks:
            continue
        for names, expected, opposite in roles:
            if not any(
                actual.name == name or actual.name.endswith("_" + name)
                for name in names
            ):
                continue
            actual_ports = actual.registers or ()
            expected_ports = expected.functions[0].registers or ()
            if len(actual_ports) != len(expected_ports) or not all(
                left == right or source_modulus_omission(left, right)
                for left, right in zip(actual_ports, expected_ports, strict=True)
            ):
                raise ValueError("Invalid owned controlled curve declaration")
            matches.append((actual, expected, opposite))
            break
    return tuple(matches)
