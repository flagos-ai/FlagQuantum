# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Source protocol order follows Qualtran v0.7.0 Controlled(Adjoint(ec_add)).

"""Bind source-ordered controls around exact curve inverse dependencies."""

import sympy

from flagquantum.algorithms.cryptography.elliptic_curve_addition import (
    elliptic_curve_addition_signature,
)
from flagquantum.core.types.register_types import montgomery_register_type
from flagquantum.core.types.signatures import Signature
from flagquantum.ecosystem.legacy.basis_vector_factories import basis_vector_factories
from flagquantum.ecosystem.legacy.symbolic_modular_controls import (
    symbolic_additional_modular_addition_program,
    symbolic_additional_modular_subtraction_program,
    symbolic_controlled_modular_doubling_program,
    symbolic_modular_subtraction_program,
)

from ..compiler.formats.component_library.resolution import ResolvedArgument
from ..compiler.registers.component_control import (
    ControlAdder,
    component_program_control_adder,
)
from ..compiler.registers.control.multi_control_component import (
    merged_pauli_control_adder,
    merged_pauli_control_program,
)
from ..compiler.registers.elliptic_curve.addition_component import (
    controlled_elliptic_curve_addition_program,
)
from ..compiler.registers.modular.additional_control_component import (
    _control_calls,
    _refused_modular_addition_control,
    additional_modular_addition_program,
    additional_modular_subtraction_program,
)
from ..compiler.registers.modular.controlled_doubling_component import (
    controlled_modular_doubling_program,
)
from ..compiler.registers.modular.controlled_modular_subtraction_component import (
    controlled_modular_subtraction_program,
)
from ..compiler.registers.modular.modular_subtraction_component import (
    modular_subtraction_program,
)
from ..compiler.registers.modular.montgomery_signature import (
    validate_dirty_montgomery_constructor,
)
from ..core.ir.program import ProgramRecord
from ..core.value_math import SymbolicInt
from ._elliptic_curve_addition_library import elliptic_curve_addition_factories
from ._elliptic_curve_adjoint_library import _curve_constructor_inverse
from ._elliptic_curve_arithmetic_library import (
    curve_modular_program,
    curve_multiplication_program,
)
from ._elliptic_curve_control_ports import (
    _KINDS,
    _SIGNATURES,
    _Arithmetic,
    _ArithmeticOwner,
    _refused_control,
)
from ._elliptic_curve_controlled_adjoint_library import reverse_controlled_curve_stage
from ._elliptic_curve_stored_control_library import control_stored_curve_stage

_SymbolicKey = tuple[type[object], SymbolicInt]


def _arithmetic_owner(
    kind: _Arithmetic,
    width: int,
    modulus: SymbolicInt,
    cv: int | None,
    inverse: bool,
    level: int,
) -> ProgramRecord:
    word = montgomery_register_type(width)
    if kind == "double":
        if level == 0:
            return curve_modular_program("ModDbl", word, modulus, adjoint=inverse)
        double = (
            symbolic_controlled_modular_doubling_program
            if isinstance(modulus, sympy.Expr)
            else controlled_modular_doubling_program
        )
        return double(word, modulus, adjoint=inverse, control_count=level)
    if kind == "subtract":
        if level == 0:
            if isinstance(modulus, sympy.Expr):
                return symbolic_modular_subtraction_program(
                    word, modulus, control_value=cv, adjoint=inverse
                )
            return (
                modular_subtraction_program
                if cv is None
                else controlled_modular_subtraction_program
            )(word, modulus, adjoint=inverse)
        subtract = (
            symbolic_additional_modular_subtraction_program
            if isinstance(modulus, sympy.Expr)
            else additional_modular_subtraction_program
        )
        return subtract(
            word, modulus, control_value=cv, adjoint=inverse, control_count=level
        )
    if level == 0:
        return curve_modular_program(
            "ModAdd" if cv is None else "CModAdd", word, modulus, adjoint=inverse
        )
    available = level if inverse else min(level, 2 if cv is None else 1)
    add = (
        symbolic_additional_modular_addition_program
        if isinstance(modulus, sympy.Expr)
        else additional_modular_addition_program
    )
    program = add(
        montgomery_register_type(width, modulus) if cv is None else word,
        modulus,
        control_value=cv,
        adjoint=inverse,
        control_count=available,
    )
    for _ in range(level - available):
        program = _refused_modular_addition_control(program)
    return program


def _directional_owner(base: ProgramRecord, role: str, level: int) -> ProgramRecord:
    if level == 0:
        return base
    return _refused_control(
        f"controlled_{role}_controls_{level}",
        Signature(base.functions[0].registers or ()),
        control_count=level,
    )


def _ordinary_inverse(
    kind: str, width: SymbolicInt, modulus: SymbolicInt, window: SymbolicInt
) -> ProgramRecord:
    arguments: dict[str, ResolvedArgument] = {"n": width, "mod": modulus}
    if kind not in {"_ECAddStepOne", "_ECAddStepSix"}:
        arguments["window_size"] = window
    owner = elliptic_curve_addition_factories()[
        "qualtran.bloqs.cryptography.ecc.ec_add." + kind
    ]
    result = _curve_constructor_inverse(kind, owner, "main", None, arguments)
    return result if isinstance(result, ProgramRecord) else ProgramRecord((result,))


def _build_controlled_curve_inverse_stage(
    kind: str,
    width: SymbolicInt,
    modulus: SymbolicInt,
    window: SymbolicInt = 1,
    *,
    control_count: int = 1,
    previous: ProgramRecord | None = None,
    arithmetic_owner: _ArithmeticOwner = _arithmetic_owner,
) -> ProgramRecord:
    """Control the source inverse graph while retaining actual refusal leaves.

    Scalar controls prefix MSB data; stage inverses reverse directional ownership.
    No opaque declaration is assigned an action or resource price. Exact known
    arithmetic owners can expose an available inverse of a refused forward child.
    """
    if type(control_count) is not int or control_count < 1:
        raise ValueError("Curve control count must be a positive integer")
    if kind not in {"_ECAddStepThree", "_ECAddStepFour"} or type(width) is not int:
        return _refused_control(
            "controlled_inverse_" + kind,
            _SIGNATURES[kind](width).adjoint(),
            control_count=control_count,
        )
    try:
        validate_dirty_montgomery_constructor(width, window, modulus)
    except (AssertionError, ZeroDivisionError):
        return _refused_control(
            "controlled_inverse_" + kind,
            _SIGNATURES[kind](width).adjoint(),
            control_count=control_count,
        )
    assert isinstance(width, int)
    if control_count == 1:
        previous = _ordinary_inverse(kind, width, modulus, window)
    assert previous is not None
    owners: list[tuple[ProgramRecord, ControlAdder]] = []
    declarations: dict[str, ControlAdder] = {}
    used = {op.callee for op in previous.functions[0].blocks[0].operations}

    def bind(original: ProgramRecord, controlled: ProgramRecord) -> None:
        root = original.functions[0]
        callback = component_program_control_adder(controlled)
        if root.blocks:
            owners.append((original, callback))
            return
        for actual in previous.functions:
            if (
                actual.name in used
                and not actual.blocks
                and (actual.name == root.name or actual.name.endswith("_" + root.name))
                and actual.registers == root.registers
            ):
                declarations[actual.name] = callback

    specifications: tuple[tuple[_Arithmetic, int | None, bool], ...] = (
        (("subtract", None, True),)
        if kind == "_ECAddStepFour"
        else (
            ("subtract", 1, True),
            ("double", None, False),
            ("double", None, True),
            ("add", None, False),
            ("add", None, True),
            ("add", 1, True),
        )
    )
    for arithmetic, cv, inverse in specifications:
        bind(
            arithmetic_owner(
                arithmetic, width, modulus, cv, inverse, control_count - 1
            ),
            arithmetic_owner(arithmetic, width, modulus, cv, inverse, control_count),
        )
    for inverse in (False, True):
        base = curve_multiplication_program(width, window, modulus, adjoint=inverse)
        role = ("multiply_inverse" if inverse else "multiply") + f"_window_{window}"
        bind(
            _directional_owner(base, role, control_count - 1),
            _directional_owner(base, role, control_count),
        )
    effect = basis_vector_factories()["qualtran.bloqs.basic_gates.z_basis.IntEffect"](
        "zero_effect", None, {"bitsize": width, "val": 0}
    )
    base = effect if isinstance(effect, ProgramRecord) else ProgramRecord((effect,))
    bind(
        _directional_owner(base, "zero_effect", control_count - 1),
        _directional_owner(base, "zero_effect", control_count),
    )
    if control_count > 2:
        owners.append(
            (
                merged_pauli_control_program(
                    (1, 1), "x", scalar_controls=control_count - 2
                ),
                merged_pauli_control_adder(
                    (1, 1), "x", scalar_controls=control_count - 2
                ),
            )
        )
    return _control_calls(previous, tuple(owners), declarations=declarations)


class CurveInverseControls:
    """Reuse immutable dependencies within one constructor-resolution lifetime.

    No SDK objects or global IR cache are retained. Constructor fields, direction
    and scalar-control count form the full key; imports still own their names.
    """

    def __init__(self) -> None:
        self._stages: dict[
            tuple[str, _SymbolicKey, _SymbolicKey, _SymbolicKey, int], ProgramRecord
        ] = {}
        self._arithmetic: dict[
            tuple[_Arithmetic, int, _SymbolicKey, int | None, bool, int], ProgramRecord
        ] = {}
        self._additions: dict[
            tuple[_SymbolicKey, _SymbolicKey, _SymbolicKey, int], ProgramRecord
        ] = {}

    def arithmetic(
        self,
        kind: _Arithmetic,
        width: int,
        modulus: SymbolicInt,
        cv: int | None,
        inverse: bool,
        level: int,
    ) -> ProgramRecord:
        key = kind, width, (type(modulus), modulus), cv, inverse, level
        if key not in self._arithmetic:
            self._arithmetic[key] = _arithmetic_owner(
                kind, width, modulus, cv, inverse, level
            )
        return self._arithmetic[key]

    def reverse_stage(
        self,
        record: ProgramRecord,
        kind: str,
        width: SymbolicInt,
        modulus: SymbolicInt,
        window: SymbolicInt = 1,
        *,
        control_count: int = 1,
    ) -> ProgramRecord:
        """Reverse the actual owned graph through the same local dependencies."""
        return reverse_controlled_curve_stage(
            record,
            kind,
            width,
            modulus,
            window,
            control_count=control_count,
            arithmetic_owner=self.arithmetic,
        )

    def control_stage(
        self,
        record: ProgramRecord,
        kind: str,
        width: SymbolicInt,
        modulus: SymbolicInt,
        window: SymbolicInt = 1,
        *,
        control_count: int,
    ) -> ProgramRecord:
        """Add a control to the actual stored graph, retaining its order."""
        return control_stored_curve_stage(
            record,
            kind,
            width,
            modulus,
            window,
            control_count=control_count,
            arithmetic_owner=self.arithmetic,
        )

    def stage(
        self,
        kind: str,
        width: SymbolicInt,
        modulus: SymbolicInt,
        window: SymbolicInt = 1,
        *,
        control_count: int = 1,
    ) -> ProgramRecord:
        if type(control_count) is not int or control_count < 1:
            raise ValueError("Curve control count must be a positive integer")
        key = (
            kind,
            (type(width), width),
            (type(modulus), modulus),
            (type(window), window),
            control_count,
        )
        if key not in self._stages:
            previous = None
            if (
                kind in {"_ECAddStepThree", "_ECAddStepFour"}
                and type(width) is int
                and control_count > 1
            ):
                previous = self.stage(
                    kind, width, modulus, window, control_count=control_count - 1
                )
            self._stages[key] = _build_controlled_curve_inverse_stage(
                kind,
                width,
                modulus,
                window,
                control_count=control_count,
                previous=previous,
                arithmetic_owner=self.arithmetic,
            )
        return self._stages[key]

    def addition(
        self,
        width: SymbolicInt,
        modulus: SymbolicInt,
        window: SymbolicInt = 1,
        *,
        control_count: int = 1,
    ) -> ProgramRecord:
        """Thread controls through six exact inverse stages in source order."""
        if type(control_count) is not int or control_count < 1:
            raise ValueError("Curve control count must be a positive integer")
        key = (
            (type(width), width),
            (type(modulus), modulus),
            (type(window), window),
            control_count,
        )
        if key not in self._additions:
            stages = tuple(
                self.stage(kind, width, modulus, window, control_count=control_count)
                for kind in reversed(_KINDS)
            )
            self._additions[key] = controlled_elliptic_curve_addition_program(
                elliptic_curve_addition_signature(width),
                stages,
                control_count=control_count,
            )
        return self._additions[key]
