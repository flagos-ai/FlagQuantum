# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructors follow locked Qualtran v0.7.0 ECC phase-estimation source files.

"""Translate original single and double curve phases without repairing leaves."""

from collections.abc import Mapping
from itertools import count

import numpy as np

from flagquantum.algorithms.cryptography.elliptic_curve_phase_estimation import (
    elliptic_curve_phase_signature,
)
from flagquantum.algorithms.cryptography.elliptic_curve_point import ECPoint
from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register
from flagquantum.ecosystem.legacy.basis_vector_factories import (
    basis_vector_factories,
    x_basis_vector_factories,
)
from flagquantum.ecosystem.legacy.controlled_factories import (
    controlled_via_and_factories,
)
from flagquantum.ecosystem.legacy.modular_addition_factories import _integer
from flagquantum.ecosystem.legacy.word_factories import _rename_program

from ..compiler.formats.component_library.arguments import (
    AffinePointArgument,
    ControlSpecification,
)
from ..compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from ..compiler.registers.component_control import (
    ControlAdder,
    component_program_control_adder,
)
from ..compiler.registers.elliptic_curve.double_phase_component import (
    curve_double_phase_program,
)
from ..compiler.registers.elliptic_curve.phase_estimation_component import (
    curve_phase_estimation_program,
)
from ..core.ir.program import FunctionRecord, ProgramRecord
from ..errors import SerializationError
from ._elliptic_curve_control_library import elliptic_curve_control_factories
from ._elliptic_curve_phase_context import PhaseContext
from ._elliptic_curve_phase_leaves import (
    basis_context,
    dirty_lifetime_context,
    window_context,
)
from ._elliptic_curve_phase_leaves import (
    source_phase_points as _source_phase_points,
)
from ._elliptic_curve_window_library import elliptic_curve_window_factories
from ._fourier_measurement_library import fourier_measurement_factories

_PHASE = "qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r.ECPhaseEstimateR"
_DOUBLE = "qualtran.bloqs.cryptography.ecc.find_ecc_private_key.FindECCPrivateKey"


def _program(record: FunctionRecord | ProgramRecord) -> ProgramRecord:
    return record if isinstance(record, ProgramRecord) else ProgramRecord((record,))


def _point(arguments: Mapping[str, ResolvedArgument], name: str) -> ECPoint:
    argument = arguments[name]
    if not isinstance(argument, AffinePointArgument):
        raise SerializationError("Curve phases require original affine point arguments")
    return ECPoint(argument.x, argument.y, argument.mod, argument.curve_a)


def _argument(point: ECPoint) -> AffinePointArgument:
    return AffinePointArgument(point.x, point.y, point.mod, point.curve_a)


def elliptic_curve_phase_factories() -> dict[str, ComponentFactory]:
    """Retain scalar opaque addition and the original unused-CBit terminal gap."""
    windows = elliptic_curve_window_factories()
    curves = elliptic_curve_control_factories()
    contexts: dict[FunctionRecord, PhaseContext] = {}
    references = count()
    measure = fourier_measurement_factories()[
        "qualtran.bloqs.cryptography._factoring_shims.MeasureQFT"
    ]
    plus = x_basis_vector_factories()["qualtran.bloqs.basic_gates.x_basis.PlusState"]
    initialize = basis_vector_factories()["qualtran.bloqs.basic_gates.z_basis.IntState"]

    def phase(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> FunctionRecord | ProgramRecord:
        required = {"n", "point"}
        if not required <= arguments.keys() or arguments.keys() - required - {
            "add_window_size",
            "mul_window_size",
        }:
            raise SerializationError("Invalid original curve phase constructor fields")
        point = _point(arguments, "point")
        width = _integer(arguments, "n")
        window = _integer({"window": arguments.get("add_window_size", 1)}, "window")
        mul = _integer({"window": arguments.get("mul_window_size", 1)}, "window")
        signature = elliptic_curve_phase_signature(width)
        if registers is not None and registers != tuple(signature):
            raise SerializationError("Invalid original curve phase register signature")
        if (
            type(width) is not int
            or (type(window) is not int and window != 1)
            or width < 0
        ):
            result = ProgramRecord(
                (FunctionRecord(name, (), registers=tuple(signature)),)
            )
            contexts[result.functions[0]] = PhaseContext(result)
            return result
        points = _source_phase_points(width, window, point)
        children = []
        point_contexts: list[PhaseContext] = []
        for index, current in enumerate(points):
            fields: dict[str, ResolvedArgument] = {"n": width, "R": _argument(current)}
            kind = "ECAddR"
            if window != 1:
                kind = "ECWindowAddR"
                fields.update(add_window_size=window, mul_window_size=mul)
            child = _program(
                windows["qualtran.bloqs.cryptography.ecc.ec_add_r." + kind](
                    f"addition_{index}", None, fields
                )
            )
            children.append(child)
            point_contexts.append(
                PhaseContext(child)
                if window == 1
                else window_context(
                    child,
                    fields,
                    curves,
                    reference_name=f"{name}__point_reference_{next(references)}",
                )
            )
        plus_program = _program(plus("plus", None, {}))
        measurement = _program(measure("measure_qft", None, {"n": width}))
        graph = curve_phase_estimation_program(
            signature,
            plus=plus_program,
            additions=tuple(children),
            measurement=measurement,
        )
        program = _rename_program(graph, name)
        calls = program.functions[0].blocks[0].operations
        owned: dict[str, PhaseContext] = {}
        state = basis_context(plus_program, plus=True, fields={})
        for call in calls[:width]:
            owned[call.callee or ""] = state
        for index, child_context in enumerate(point_contexts):
            owned[calls[width + index].callee or ""] = child_context
        owned[calls[-1].callee or ""] = PhaseContext(measurement)
        contexts[program.functions[0]] = PhaseContext(program, owned)
        return program

    def double(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        required = {"n", "base_point", "public_key"}
        if not required <= arguments.keys() or arguments.keys() - required - {
            "add_window_size",
            "mul_window_size",
        }:
            raise SerializationError(
                "Invalid original double curve phase constructor fields"
            )
        if registers is not None and registers != ():
            raise SerializationError("Original double curve phase has no public ports")
        base, key = (_point(arguments, field) for field in ("base_point", "public_key"))
        width = _integer(arguments, "n")
        options: dict[str, ResolvedArgument] = {
            "n": width,
            "add_window_size": arguments.get("add_window_size", 1),
            "mul_window_size": arguments.get("mul_window_size", 1),
        }
        # The source checks consistency in model properties, not graph admission.
        initial_x = _program(
            initialize("initial_x", None, {"bitsize": width, "val": base.x})
        )
        initial_y = _program(
            initialize("initial_y", None, {"bitsize": width, "val": base.y})
        )
        base_phase = _program(
            phase("base_phase", None, {**options, "point": _argument(base)})
        )
        key_phase = _program(
            phase("key_phase", None, {**options, "point": _argument(key)})
        )
        graph = curve_double_phase_program(
            initialize_x=initial_x,
            initialize_y=initial_y,
            base_phase=base_phase,
            key_phase=key_phase,
        )
        program = _rename_program(graph, name)
        calls = program.functions[0].blocks[0].operations
        functions = {function.name: function for function in program.functions}
        owned = {
            calls[0].callee
            or "": basis_context(
                initial_x, plus=False, fields={"bitsize": width, "val": base.x}
            ),
            calls[1].callee
            or "": basis_context(
                initial_y, plus=False, fields={"bitsize": width, "val": base.y}
            ),
            calls[2].callee or "": contexts[base_phase.functions[0]],
            calls[3].callee or "": contexts[key_phase.functions[0]],
        }
        for call in calls[4:]:
            function = functions[call.callee or ""]
            owned[function.name] = dirty_lifetime_context(
                ProgramRecord((function,)), width
            )
        contexts[program.functions[0]] = PhaseContext(program, owned)
        return program

    def context(child: object) -> PhaseContext:
        if not isinstance(child, FunctionRecord) or child not in contexts:
            raise SerializationError("Missing exact phase constructor context")
        return contexts[child]

    def store(
        value: PhaseContext, registers: tuple[Register, ...] | None
    ) -> ProgramRecord:
        if registers is not None and registers != value.program.functions[0].registers:
            raise SerializationError("Invalid transformed phase source signature")
        contexts[value.program.functions[0]] = value
        return value.program

    def adjoint(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        if set(arguments) != {"subbloq"}:
            raise SerializationError("Phase adjoint requires its original subbloq")
        return store(context(arguments["subbloq"]).adjoint(name), registers)

    def positive(child: FunctionRecord) -> tuple[ProgramRecord, ControlAdder]:
        value = context(child).controlled(child.name + "_positive")
        store(value, None)
        return value.program, component_program_control_adder(value.program)

    def controlled(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        spec = arguments.get("ctrl_spec")
        if (
            set(arguments) != {"subbloq", "ctrl_spec"}
            or not isinstance(spec, ControlSpecification)
            or len(spec.clauses) != 1
            or spec.clauses[0][0] != quantum_bit_type()
            or spec.clauses[0][1].shape != ()
            or spec.clauses[0][1].item() != 1
        ):
            raise SerializationError("Phase control requires one positive scalar QBit")
        return store(context(arguments["subbloq"]).controlled(name), registers)

    predicate_key = "qualtran.bloqs.mcmt.controlled_via_and.ControlledViaAnd"
    predicate_owner = controlled_via_and_factories(
        control_system=positive, allow_symbolic_targets=True
    )[predicate_key]

    def predicate(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        child, spec = arguments.get("subbloq"), arguments.get("ctrl_spec")
        original = context(child)
        if set(arguments) != {"subbloq", "ctrl_spec"} or not isinstance(
            spec, ControlSpecification
        ):
            raise SerializationError("Invalid phase predicate source fields")
        program = _program(predicate_owner(name, registers, arguments))

        def inverse(target: str) -> PhaseContext:
            owner = original.adjoint(target + "_child")
            store(owner, None)
            result = predicate(
                target, None, {"subbloq": owner.program.functions[0], "ctrl_spec": spec}
            )
            return contexts[result.functions[0]]

        def control(target: str) -> PhaseContext:
            combined = ControlSpecification(
                ((quantum_bit_type(), np.array(1)), *spec.clauses)
            )
            result = predicate(target, None, {"subbloq": child, "ctrl_spec": combined})
            return contexts[result.functions[0]]

        return store(
            PhaseContext(program, inverse_owner=inverse, control_owner=control),
            registers,
        )

    return {
        _PHASE: phase,
        _DOUBLE: double,
        "qualtran._infra.adjoint.Adjoint": adjoint,
        "qualtran._infra.controlled.Controlled": controlled,
        predicate_key: predicate,
    }
