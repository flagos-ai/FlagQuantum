# Copyright 2023-2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructor control protocols follow locked Qualtran v0.7.0 mod_arithmetic.

"""Keep modular constructor provenance across exact inverses and added controls."""

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import Literal

import sympy

from flagquantum.compiler.formats.component_library.arguments import (
    ControlSpecification,
)
from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.formats.montgomery_port_views import restore_montgomery_ports
from flagquantum.compiler.registers.component_control import (
    ControlAdder,
    _stored_control_adder,
)
from flagquantum.compiler.registers.modular.additional_control_component import (
    additional_modular_addition_program,
    additional_modular_subtraction_program,
)
from flagquantum.compiler.registers.modular.controlled_modular_addition_component import (
    controlled_modular_addition_program,
)
from flagquantum.compiler.registers.modular.controlled_modular_subtraction_component import (
    controlled_modular_subtraction_program,
)
from flagquantum.compiler.registers.modular.modular_addition_component import (
    modular_addition_program,
)
from flagquantum.compiler.registers.modular.modular_subtraction_component import (
    modular_subtraction_program,
)
from flagquantum.core.ir.program import FunctionRecord, ProgramRecord
from flagquantum.core.types.register_types import (
    montgomery_register_type,
    quantum_bit_type,
)
from flagquantum.core.types.registers import Register, RegisterType
from flagquantum.core.value_math import SymbolicInt
from flagquantum.ecosystem.legacy.controlled_factories import (
    controlled_via_and_factories,
)
from flagquantum.ecosystem.legacy.modular_addition_factories import (
    _integer,
    _symbolic_addition,
    modular_addition_factories,
)
from flagquantum.ecosystem.legacy.modular_subtraction_factories import (
    modular_subtraction_factories,
)
from flagquantum.ecosystem.legacy.symbolic_modular_controls import (
    symbolic_additional_modular_addition_program,
    symbolic_additional_modular_subtraction_program,
    symbolic_modular_subtraction_program,
)
from flagquantum.ecosystem.legacy.word_factories import _rename_program
from flagquantum.errors import SerializationError

_Kind = Literal["ModAdd", "CModAdd", "ModSub", "CModSub"]


def modular_control_factories(
    *,
    controlled_factory: ComponentFactory | None = None,
    adjoint_factory: ComponentFactory | None = None,
) -> dict[str, ComponentFactory]:
    """Resolve finite-width modular source owners and repeated additional controls.

    Existing forward factories retain their symbolic scope. Added controls and
    exact inverse construction support concrete or unresolved symbolic moduli;
    symbolic constants retain actual AddK refusals. Other source-success
    contexts remain explicit unsupported native boundaries.
    Unknown children delegate only to supplied owners, never signature guesses.
    """
    factories = {**modular_addition_factories(), **modular_subtraction_factories()}
    recipes: dict[
        FunctionRecord, tuple[_Kind, dict[str, ResolvedArgument], bool, int]
    ] = {}

    def parameters(
        kind: _Kind, arguments: Mapping[str, ResolvedArgument]
    ) -> tuple[RegisterType, SymbolicInt, int | None]:
        modulus = _integer(arguments, "mod")
        dtype = (
            montgomery_register_type(_integer(arguments, "bitsize"), modulus)
            if kind == "ModAdd"
            else arguments["dtype"]
        )
        if (
            not isinstance(dtype, RegisterType)
            or type(dtype.num_qubits) is not int
            or (type(modulus) is not int and not isinstance(modulus, sympy.Expr))
        ):
            raise SerializationError(
                "This modular control scope requires concrete width and integer or unresolved modulus"
            )
        cv = arguments.get("cv", 1) if kind.startswith("C") else None
        if cv is not None and (type(cv) is not int or cv not in (0, 1)):
            raise SerializationError("Modular control value must be binary")
        assert isinstance(cv, int) or cv is None
        return dtype, modulus, cv

    def make(
        kind: _Kind,
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
        inverse: bool = False,
        control_count: int = 0,
    ) -> FunctionRecord | ProgramRecord:
        if control_count:
            dtype, modulus, cv = parameters(kind, arguments)
            if isinstance(modulus, sympy.Expr):
                program = (
                    symbolic_additional_modular_addition_program
                    if kind.endswith("Add")
                    else symbolic_additional_modular_subtraction_program
                )(
                    dtype,
                    modulus,
                    control_value=cv,
                    adjoint=inverse,
                    control_count=control_count,
                )
            else:
                program = (
                    additional_modular_addition_program
                    if kind.endswith("Add")
                    else additional_modular_subtraction_program
                )(
                    dtype,
                    modulus,
                    control_value=cv,
                    adjoint=inverse,
                    control_count=control_count,
                )
            if registers is not None and registers != program.functions[0].registers:
                program = restore_montgomery_ports(program, registers)
            program = _rename_program(program, name)
            recipes[program.functions[0]] = (
                kind,
                dict(arguments),
                inverse,
                control_count,
            )
            return program
        module = "mod_addition" if kind.endswith("Add") else "mod_subtraction"
        result = factories[f"qualtran.bloqs.mod_arithmetic.{module}.{kind}"](
            name, registers, arguments
        )
        if inverse:
            dtype, modulus, cv = parameters(kind, arguments)
            if isinstance(modulus, sympy.Expr):
                program = (
                    _symbolic_addition(
                        dtype,
                        modulus,
                        controlled=cv is not None,
                        control_value=1 if cv is None else cv,
                        adjoint=True,
                    )
                    if kind.endswith("Add")
                    else symbolic_modular_subtraction_program(
                        dtype, modulus, control_value=cv, adjoint=True
                    )
                )
            elif kind == "ModAdd":
                program = modular_addition_program(
                    dtype.num_qubits, modulus, adjoint=True
                )
            elif kind == "CModAdd":
                assert cv is not None
                program = controlled_modular_addition_program(
                    dtype, modulus, control_value=cv, adjoint=True
                )
            elif kind == "ModSub":
                program = modular_subtraction_program(dtype, modulus, adjoint=True)
            else:
                assert cv is not None
                program = controlled_modular_subtraction_program(
                    dtype, modulus, control_value=cv, adjoint=True
                )
            if registers is not None and registers != program.functions[0].registers:
                program = restore_montgomery_ports(program, registers)
            result = _rename_program(program, name)
        root = result.functions[0] if isinstance(result, ProgramRecord) else result
        recipes[root] = kind, dict(arguments), inverse, control_count
        return result

    def inverse(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> FunctionRecord | ProgramRecord:
        child = arguments.get("subbloq")
        if (
            set(arguments) == {"subbloq"}
            and isinstance(child, FunctionRecord)
            and child in recipes
        ):
            kind, values, direction, count = recipes[child]
            return make(kind, name, registers, values, not direction, count)
        if adjoint_factory is not None:
            return adjoint_factory(name, registers, arguments)
        raise SerializationError("Missing exact modular adjoint constructor context")

    def positive(child: FunctionRecord) -> tuple[ProgramRecord, ControlAdder]:
        if child not in recipes:
            raise SerializationError(
                "Missing modular positive-control constructor context"
            )
        kind, values, direction, count = recipes[child]
        program = make(
            kind, child.name + "_positive", None, values, direction, count + 1
        )
        assert isinstance(program, ProgramRecord)
        return program, _stored_control_adder(program.functions[0])

    def controlled(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> FunctionRecord | ProgramRecord:
        child, spec = arguments.get("subbloq"), arguments.get("ctrl_spec")
        if not isinstance(child, FunctionRecord) or child not in recipes:
            if controlled_factory is not None:
                return controlled_factory(name, registers, arguments)
            raise SerializationError("Missing modular controlled constructor context")
        if (
            set(arguments) != {"subbloq", "ctrl_spec"}
            or not isinstance(spec, ControlSpecification)
            or len(spec.clauses) != 1
            or spec.clauses[0][0] != quantum_bit_type()
            or spec.clauses[0][1].shape != ()
            or spec.clauses[0][1].item() != 1
        ):
            raise SerializationError(
                "Modular control requires one positive scalar QBit"
            )
        program, _ = positive(child)
        recipe = recipes[program.functions[0]]
        if registers is not None and registers != program.functions[0].registers:
            program = restore_montgomery_ports(
                _rename_program(program, "main"), registers
            )
        program = _rename_program(program, name)
        recipes[program.functions[0]] = recipe
        return program

    predicate_factories = controlled_via_and_factories(control_system=positive)
    predicate_name = "qualtran.bloqs.mcmt.controlled_via_and.ControlledViaAnd"

    def predicate(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> FunctionRecord | ProgramRecord:
        child = arguments.get("subbloq")
        if (
            isinstance(child, FunctionRecord)
            and child in recipes
            and recipes[child][0] == "ModAdd"
        ):
            kind, values, direction, count = recipes[child]
            dtype, _, _ = parameters(kind, values)
            qualified = replace(
                child,
                name=child.name + "_qualified",
                blocks=(),
                registers=tuple(
                    (
                        Register(
                            register.name, dtype, register.shape_symbolic, register.side
                        )
                        if register.name in {"x", "y"}
                        else register
                    )
                    for register in child.registers or ()
                ),
            )
            recipes[qualified] = kind, values, direction, count
            program = predicate_factories[predicate_name](
                name, None, {**arguments, "subbloq": qualified}
            )
            assert isinstance(program, ProgramRecord)
            if registers is not None and registers != program.functions[0].registers:
                program = restore_montgomery_ports(
                    _rename_program(program, "main"), registers
                )
            return _rename_program(program, name)
        return predicate_factories[predicate_name](name, registers, arguments)

    result = dict(factories)
    for kind in ("ModAdd", "CModAdd", "ModSub", "CModSub"):
        module = "mod_addition" if kind.endswith("Add") else "mod_subtraction"
        result[f"qualtran.bloqs.mod_arithmetic.{module}.{kind}"] = partial(make, kind)
    result["qualtran.bloqs.mod_arithmetic.ModAdd"] = result[
        "qualtran.bloqs.mod_arithmetic.mod_addition.ModAdd"
    ]
    result.update(
        {
            "qualtran._infra.adjoint.Adjoint": inverse,
            "qualtran._infra.controlled.Controlled": controlled,
            predicate_name: predicate,
        }
    )
    return result
