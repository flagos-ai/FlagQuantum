# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructor control follows locked Qualtran v0.7.0 ecc/ec_add.py.

"""Bind explicit controlled curve-stage dependencies without source SDK objects."""

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import Literal

import sympy

from flagquantum.algorithms.cryptography.elliptic_curve_addition import (
    elliptic_curve_addition_signature,
)
from flagquantum.algorithms.cryptography.elliptic_curve_addition_coordinates import (
    addition_coordinates_signature,
)
from flagquantum.algorithms.cryptography.elliptic_curve_addition_products import (
    addition_products_signature,
)
from flagquantum.algorithms.cryptography.elliptic_curve_fixed_point import (
    fixed_point_addition_signature,
)
from flagquantum.core.types.register_types import (
    montgomery_register_type,
    quantum_bit_type,
)
from flagquantum.core.types.registers import Register
from flagquantum.core.types.signatures import Signature
from flagquantum.ecosystem.legacy.basis_vector_factories import basis_vector_factories
from flagquantum.ecosystem.legacy.controlled_factories import (
    controlled_via_and_factories,
)
from flagquantum.ecosystem.legacy.fixed_gate_factories import fixed_gate_factories
from flagquantum.ecosystem.legacy.modular_addition_factories import _integer
from flagquantum.ecosystem.legacy.symbolic_modular_controls import (
    symbolic_additional_modular_addition_program,
    symbolic_additional_modular_subtraction_program,
    symbolic_controlled_modular_doubling_program,
)
from flagquantum.ecosystem.legacy.word_factories import _rename_program

from ..compiler.formats.component_library.arguments import (
    AffinePointArgument,
    ControlSpecification,
)
from ..compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from ..compiler.registers.bits.bitwise_component_control import (
    _controlled_cx,
    _toffoli_function,
)
from ..compiler.registers.component_control import (
    ControlAdder,
    _stored_control_adder,
    component_program_control_adder,
    control_component_program,
)
from ..compiler.registers.control.component_bookkeeping import (
    bookkeeping_scalar_control_adder,
)
from ..compiler.registers.control.multi_control_component import (
    merged_pauli_control_adder,
    merged_pauli_control_program,
)
from ..compiler.registers.elliptic_curve.addition_component import (
    controlled_elliptic_curve_addition_program,
)
from ..compiler.registers.elliptic_curve.addition_coordinates_component import (
    addition_coordinates_program,
)
from ..compiler.registers.elliptic_curve.addition_products_component import (
    addition_products_program,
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
from ..compiler.registers.modular.montgomery_signature import (
    montgomery_product_signature,
    validate_dirty_montgomery_constructor,
)
from ..core.ir.program import FunctionRecord, ProgramRecord, verify_program_record
from ..core.value_math import SymbolicInt
from ..errors import SerializationError
from ._elliptic_curve_control_ports import _KINDS, _SIGNATURES, _refused_control
from ._elliptic_curve_inverse_control_library import (
    CurveInverseControls,
)
from ._elliptic_curve_window_control_library import controlled_curve_window_addition


def controlled_curve_arithmetic_stage(
    kind: Literal["coordinates", "products"],
    width: int,
    modulus: SymbolicInt,
    window: SymbolicInt = 1,
    *,
    control_count: int = 1,
) -> ProgramRecord:
    """Compose all source-available positive-controlled coordinate/product calls.

    Data words retain source MSB order and the original optional inner control.
    Dirty multiplication and IntState controls are genuine directional refusals,
    not substitutes for available arithmetic. Rounded multiplier history retains
    the source rounded expression for symbolic windows. Concrete constructor
    constraints remain enforced. Unresolved source leaves prevent physical binding.
    """
    if type(control_count) is not int or control_count < 1:
        raise ValueError("Curve control count must be a positive integer")
    if control_count > 1:
        return _repeated_curve_arithmetic_stage(
            kind, width, modulus, window, control_count
        )
    validate_dirty_montgomery_constructor(width, window, modulus)
    add_owner = (
        symbolic_additional_modular_addition_program
        if isinstance(modulus, sympy.Expr)
        else additional_modular_addition_program
    )
    subtract_owner = (
        symbolic_additional_modular_subtraction_program
        if isinstance(modulus, sympy.Expr)
        else additional_modular_subtraction_program
    )
    double_owner = (
        symbolic_controlled_modular_doubling_program
        if isinstance(modulus, sympy.Expr)
        else controlled_modular_doubling_program
    )
    dtype = montgomery_register_type(width)
    signature = (
        addition_coordinates_signature
        if kind == "coordinates"
        else addition_products_signature
    )(width)
    adders: dict[str, ControlAdder] = {}
    transient: set[str] = set()

    def owner(name: str, controlled: ProgramRecord) -> ProgramRecord:
        ports = controlled.functions[0].registers
        assert ports is not None
        transient.add(name)
        adders[name] = component_program_control_adder(controlled)
        return ProgramRecord((FunctionRecord(name, (), registers=ports[1:]),))

    multiply, multiply_adjoint = (
        owner(
            name,
            _refused_control(
                f"controlled_{name}_window_{window}",
                montgomery_product_signature(width, window, modulus, adjoint=inverse),
            ),
        )
        for name, inverse in (("multiply", False), ("multiply_inverse", True))
    )
    state = basis_vector_factories()["qualtran.bloqs.basic_gates.z_basis.IntState"](
        "zero", None, {"bitsize": width, "val": 0}
    )
    state_root = state.functions[0] if isinstance(state, ProgramRecord) else state
    assert state_root.registers is not None
    zero = owner(
        "zero", _refused_control("controlled_zero", Signature(state_root.registers))
    )
    cnot = fixed_gate_factories()["qualtran.bloqs.basic_gates.cnot.CNOT"](
        "cnot", None, {}
    )
    assert isinstance(cnot, FunctionRecord)
    cnot_program = ProgramRecord((cnot,))
    adders["cnot"] = _controlled_cx
    if kind == "coordinates":
        program = addition_coordinates_program(
            signature,
            multiply=multiply,
            multiply_adjoint=multiply_adjoint,
            zero=zero,
            cnot=cnot_program,
            controlled_subtract=owner(
                "controlled_subtract",
                subtract_owner(dtype, modulus, control_value=1),
            ),
            double=owner("double", double_owner(dtype, modulus)),
            add=owner(
                "add",
                add_owner(montgomery_register_type(width, modulus), modulus),
            ),
            controlled_add=owner(
                "controlled_add",
                add_owner(dtype, modulus, control_value=1),
            ),
            add_adjoint=owner(
                "add_inverse",
                add_owner(
                    montgomery_register_type(width, modulus), modulus, adjoint=True
                ),
            ),
            double_adjoint=owner(
                "double_inverse",
                double_owner(dtype, modulus, adjoint=True),
            ),
        )
    else:
        program = addition_products_program(
            signature,
            zero=zero,
            cnot=cnot_program,
            multiply=multiply,
            multiply_adjoint=multiply_adjoint,
            subtract=owner("subtract", subtract_owner(dtype, modulus)),
        )
    functions = {function.name: function for function in program.functions}
    for operation in program.functions[0].blocks[0].operations:
        assert operation.callee is not None
        if operation.callee not in adders:
            adders[operation.callee] = bookkeeping_scalar_control_adder(
                functions[operation.callee]
            )
    program = control_component_program(
        replace(program, functions=(*program.functions, _toffoli_function())), adders
    )
    # These temporary ordinary declarations only supplied the canonical stage layout.
    program = replace(
        program,
        functions=tuple(
            function for function in program.functions if function.name not in transient
        ),
    )
    diagnostics = verify_program_record(program)
    if diagnostics:
        raise ValueError(f"Invalid controlled curve stage: {diagnostics}")
    return program


def _repeated_curve_arithmetic_stage(
    kind: Literal["coordinates", "products"],
    width: int,
    modulus: SymbolicInt,
    window: SymbolicInt,
    count: int,
) -> ProgramRecord:
    """Use explicit source arithmetic and genuine directional frontiers."""
    previous = controlled_curve_arithmetic_stage(
        kind, width, modulus, window, control_count=count - 1
    )
    add = (
        symbolic_additional_modular_addition_program
        if isinstance(modulus, sympy.Expr)
        else additional_modular_addition_program
    )
    subtract = (
        symbolic_additional_modular_subtraction_program
        if isinstance(modulus, sympy.Expr)
        else additional_modular_subtraction_program
    )
    double = (
        symbolic_controlled_modular_doubling_program
        if isinstance(modulus, sympy.Expr)
        else controlled_modular_doubling_program
    )
    word = montgomery_register_type(width)
    owners: list[tuple[ProgramRecord, ControlAdder]] = []

    def addition(
        level: int, cv: int | None = None, inverse: bool = False
    ) -> ProgramRecord:
        limit = 2 if cv is None else 1
        available = level if inverse else min(level, limit)
        result = add(
            montgomery_register_type(width, modulus) if cv is None else word,
            modulus,
            control_value=cv,
            adjoint=inverse,
            control_count=available,
        )
        for _ in range(level - available):
            result = _refused_modular_addition_control(result)
        return result

    if kind == "coordinates":
        pairs = [
            (
                subtract(word, modulus, control_value=1, control_count=count - 1),
                subtract(word, modulus, control_value=1, control_count=count),
            ),
            (
                double(word, modulus, control_count=count - 1),
                double(word, modulus, control_count=count),
            ),
            (addition(count - 1), addition(count)),
            (addition(count - 1, 1), addition(count, 1)),
            (addition(count - 1, inverse=True), addition(count, inverse=True)),
            (
                double(word, modulus, adjoint=True, control_count=count - 1),
                double(word, modulus, adjoint=True, control_count=count),
            ),
        ]
    else:
        pairs = [
            (
                subtract(word, modulus, control_count=count - 1),
                subtract(word, modulus, control_count=count),
            )
        ]
    owners.extend((old, component_program_control_adder(new)) for old, new in pairs)
    for name, inverse in (("multiply", False), ("multiply_inverse", True)):
        old = _refused_control(
            f"controlled_{name}_window_{window}",
            montgomery_product_signature(width, window, modulus, adjoint=inverse),
        )
        for _ in range(count - 2):
            old = _refused_control(
                "controlled_" + old.functions[0].name,
                Signature(old.functions[0].registers or ()),
            )
        new = _refused_control(
            "controlled_" + old.functions[0].name,
            Signature(old.functions[0].registers or ()),
        )
        owners.append((old, component_program_control_adder(new)))
    state = basis_vector_factories()["qualtran.bloqs.basic_gates.z_basis.IntState"](
        "zero", None, {"bitsize": width, "val": 0}
    )
    root = state.functions[0] if isinstance(state, ProgramRecord) else state
    old = _refused_control("controlled_zero", Signature(root.registers or ()))
    for _ in range(count - 2):
        old = _refused_control(
            "controlled_" + old.functions[0].name,
            Signature(old.functions[0].registers or ()),
        )
    new = _refused_control(
        "controlled_" + old.functions[0].name,
        Signature(old.functions[0].registers or ()),
    )
    owners.append((old, component_program_control_adder(new)))
    if count > 2:
        owners.append(
            (
                merged_pauli_control_program((1, 1), "x", scalar_controls=count - 2),
                merged_pauli_control_adder((1, 1), "x", scalar_controls=count - 2),
            )
        )
    return _control_calls(previous, tuple(owners))


def _controlled_stage_or_refusal(
    kind: str,
    width: SymbolicInt,
    modulus: SymbolicInt,
    window: SymbolicInt,
    *,
    control_count: int = 1,
) -> ProgramRecord:
    if kind not in {"_ECAddStepThree", "_ECAddStepFour"} or type(width) is not int:
        signature = _SIGNATURES[kind](width)
    else:
        try:
            validate_dirty_montgomery_constructor(width, window, modulus)
        except (AssertionError, ZeroDivisionError):
            signature = _SIGNATURES[kind](width)
        else:
            return controlled_curve_arithmetic_stage(
                "coordinates" if kind == "_ECAddStepThree" else "products",
                width,
                modulus,
                window,
                control_count=control_count,
            )
    result = _refused_control("controlled_" + kind, signature)
    for _ in range(control_count - 1):
        result = _refused_control(
            "controlled_" + result.functions[0].name,
            Signature(result.functions[0].registers or ()),
        )
    return result


def controlled_curve_addition(
    width: SymbolicInt,
    modulus: SymbolicInt,
    window: SymbolicInt = 1,
    *,
    control_count: int = 1,
) -> ProgramRecord:
    """Keep all six source stages at each independent scalar control level."""
    stages = tuple(
        _controlled_stage_or_refusal(
            kind, width, modulus, window, control_count=control_count
        )
        for kind in _KINDS
    )
    return controlled_elliptic_curve_addition_program(
        elliptic_curve_addition_signature(width), stages, control_count=control_count
    )


def elliptic_curve_control_factories() -> dict[str, ComponentFactory]:
    """Resolve controlled curve roots using explicit source constructor references.

    This control-only catalogue declares ordinary children as constructor
    references; plain forward execution uses elliptic_curve_addition_factories.
    Requested controlled parents retain all available bodies. Arithmetic bodies
    require concrete n and concrete or unresolved mod; genuine refusal
    declarations retain symbolic metadata.
    """
    recipes: dict[
        FunctionRecord, tuple[str, dict[str, ResolvedArgument], int, bool]
    ] = {}
    programs: dict[FunctionRecord, ProgramRecord] = {}
    reverse_sources: dict[FunctionRecord, FunctionRecord] = {}
    stored_controls: set[FunctionRecord] = set()
    predicate_recipes: dict[
        FunctionRecord, tuple[FunctionRecord, ControlSpecification]
    ] = {}
    inverse_controls = CurveInverseControls()

    def reference(
        kind: str,
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> FunctionRecord:
        if kind == "ECWindowAddR":
            if (
                not {"n", "R", "add_window_size"} <= arguments.keys()
                or arguments.keys() - {"n", "R", "add_window_size", "mul_window_size"}
                or not isinstance(arguments["R"], AffinePointArgument)
            ):
                raise SerializationError(
                    "Invalid curve window control constructor fields"
                )
            width = _integer(arguments, "n")
            window = _integer(arguments, "add_window_size")
            _integer({"window": arguments.get("mul_window_size", 1)}, "window")
            signature = fixed_point_addition_signature(width, window)
            if registers is not None and registers != tuple(signature):
                raise SerializationError(
                    "Invalid curve window control reference signature"
                )
            result = FunctionRecord(name, (), registers=tuple(signature))
            recipes[result] = kind, dict(arguments), 0, False
            return result
        allowed = {"n", "mod"} | (
            {"window_size"} if kind not in {"_ECAddStepOne", "_ECAddStepSix"} else set()
        )
        if not {"n", "mod"} <= arguments.keys() or arguments.keys() - allowed:
            raise SerializationError("Invalid curve control constructor fields")
        width = _integer(arguments, "n")
        _integer(arguments, "mod")
        if "window_size" in arguments:
            _integer(arguments, "window_size")
        signature = (
            elliptic_curve_addition_signature if kind == "ECAdd" else _SIGNATURES[kind]
        )(width)
        if registers is not None and registers != tuple(signature):
            raise SerializationError("Invalid curve control reference signature")
        result = FunctionRecord(name, (), registers=tuple(signature))
        recipes[result] = kind, dict(arguments), 0, False
        return result

    def render(
        kind: str, arguments: Mapping[str, ResolvedArgument], count: int, inverse: bool
    ) -> ProgramRecord:
        if kind == "ECWindowAddR":
            width = _integer(arguments, "n")
            window = _integer(arguments, "add_window_size")
            if type(window) is not int:
                raise SerializationError(
                    "Symbolic curve address window cannot decompose"
                )
            point = arguments["R"]
            assert isinstance(point, AffinePointArgument)
            mul_window = _integer(
                {"window": arguments.get("mul_window_size", 1)}, "window"
            )
            addition = (
                inverse_controls.addition if inverse else controlled_curve_addition
            )(width, int(point.mod), mul_window, control_count=count)
            return controlled_curve_window_addition(
                width, point, window, addition=addition, control_count=count
            )
        width, modulus = (_integer(arguments, key) for key in ("n", "mod"))
        window = _integer(
            {"window_size": arguments.get("window_size", 1)}, "window_size"
        )
        if kind == "ECAdd":
            return (
                inverse_controls.addition if inverse else controlled_curve_addition
            )(width, modulus, window, control_count=count)
        return (inverse_controls.stage if inverse else _controlled_stage_or_refusal)(
            kind, width, modulus, window, control_count=count
        )

    def positive(child: FunctionRecord) -> tuple[ProgramRecord, ControlAdder]:
        if child not in recipes:
            raise SerializationError("Missing curve control constructor context")
        kind, arguments, count, inverse = recipes[child]
        stored = child in reverse_sources or child in stored_controls
        if stored:
            program = inverse_controls.control_stage(
                programs[child],
                kind,
                _integer(arguments, "n"),
                _integer(arguments, "mod"),
                _integer({"window": arguments.get("window_size", 1)}, "window"),
                control_count=count,
            )
        else:
            program = render(kind, arguments, count + 1, inverse)
        count += 1
        program = _rename_program(program, child.name + "_positive")
        recipes[program.functions[0]] = kind, arguments, count, inverse
        programs[program.functions[0]] = program
        if stored:
            stored_controls.add(program.functions[0])
        return program, _stored_control_adder(program.functions[0])

    def adjoint(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> FunctionRecord | ProgramRecord:
        child = arguments.get("subbloq")
        if set(arguments) != {"subbloq"} or not isinstance(child, FunctionRecord):
            raise SerializationError(
                "Missing curve inverse/control constructor context"
            )
        if child in predicate_recipes:
            original, spec = predicate_recipes[child]
            inverse_owner = adjoint(
                original.name + "_predicate_inverse", None, {"subbloq": original}
            )
            inverse_child = (
                inverse_owner.functions[0]
                if isinstance(inverse_owner, ProgramRecord)
                else inverse_owner
            )
            return predicate(
                name, registers, {"subbloq": inverse_child, "ctrl_spec": spec}
            )
        if child not in recipes:
            raise SerializationError(
                "Missing curve inverse/control constructor context"
            )
        kind, fields, count, inverse = recipes[child]
        expected = tuple(Signature(child.registers or ()).adjoint())
        if registers is not None and registers != expected:
            raise SerializationError("Invalid curve inverse/control signature")
        if child in reverse_sources:
            original = reverse_sources[child]
            program = _rename_program(programs[original], name)
            recipes[program.functions[0]] = recipes[original]
            programs[program.functions[0]] = program
            if original in stored_controls:
                stored_controls.add(program.functions[0])
            return program
        inverse = not inverse
        if count:
            if kind in {"ECAdd", "ECWindowAddR"}:
                # These parent decompositions adjoint each controlled child
                # through its own source protocol, rather than recursively
                # reversing the child's already-controlled implementation.
                program = render(kind, fields, count, inverse)
            else:
                program = inverse_controls.reverse_stage(
                    programs[child],
                    kind,
                    _integer(fields, "n"),
                    _integer(fields, "mod"),
                    _integer({"window": fields.get("window_size", 1)}, "window"),
                    control_count=count,
                )
            program = _rename_program(program, name)
            if program.functions[0].registers != expected:
                raise SerializationError(
                    "Invalid explicit controlled adjoint signature"
                )
            recipes[program.functions[0]] = kind, fields, count, inverse
            programs[program.functions[0]] = program
            if kind not in {"ECAdd", "ECWindowAddR"}:
                reverse_sources[program.functions[0]] = child
            return program
        # Ordinary entries in this control-only catalogue are references.
        result = FunctionRecord(name, (), registers=expected)
        recipes[result] = kind, fields, count, inverse
        return result

    def controlled(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        child, spec = arguments.get("subbloq"), arguments.get("ctrl_spec")
        if (
            set(arguments) != {"subbloq", "ctrl_spec"}
            or not isinstance(child, FunctionRecord)
            or not isinstance(spec, ControlSpecification)
            or len(spec.clauses) != 1
            or spec.clauses[0][0] != quantum_bit_type()
            or spec.clauses[0][1].shape != ()
            or spec.clauses[0][1].item() != 1
        ):
            raise SerializationError("Curve control requires one positive scalar QBit")
        program, _ = positive(child)
        if registers is not None and registers != program.functions[0].registers:
            raise SerializationError("Invalid controlled curve signature")
        recipe = recipes[program.functions[0]]
        stored = program.functions[0] in stored_controls
        program = _rename_program(program, name)
        recipes[program.functions[0]] = recipe
        programs[program.functions[0]] = program
        if stored:
            stored_controls.add(program.functions[0])
        return program

    predicate_name = "qualtran.bloqs.mcmt.controlled_via_and.ControlledViaAnd"
    predicate_owner = controlled_via_and_factories(
        control_system=positive, allow_symbolic_targets=True
    )[predicate_name]

    def predicate(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> FunctionRecord | ProgramRecord:
        result = predicate_owner(name, registers, arguments)
        child, spec = arguments["subbloq"], arguments["ctrl_spec"]
        assert isinstance(child, FunctionRecord)
        assert isinstance(spec, ControlSpecification)
        root = result.functions[0] if isinstance(result, ProgramRecord) else result
        predicate_recipes[root] = child, spec
        return result

    return {
        "qualtran.bloqs.cryptography.ecc.ec_add_r.ECWindowAddR": partial(
            reference, "ECWindowAddR"
        ),
        **{
            "qualtran.bloqs.cryptography.ecc.ec_add." + kind: partial(reference, kind)
            for kind in (*_KINDS, "ECAdd")
        },
        "qualtran._infra.controlled.Controlled": controlled,
        "qualtran._infra.adjoint.Adjoint": adjoint,
        predicate_name: predicate,
    }
