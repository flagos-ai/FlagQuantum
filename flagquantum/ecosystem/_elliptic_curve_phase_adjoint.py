# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructor adjoints follow Qualtran v0.7.0 ECC phase source graphs.

"""Reverse known phase parents through explicit state, curve and shim owners."""

from collections.abc import Mapping

from ..algorithms.primitives.elliptic_curve_phase_estimation import (
    phase_addition_points,
)
from ..algorithms.primitives.elliptic_curve_point import ECPoint
from ..compiler.formats.legacy_basis_vector_factories import (
    basis_vector_factories,
    x_basis_vector_factories,
)
from ..compiler.formats.legacy_component_arguments import AffinePointArgument
from ..compiler.formats.legacy_component_resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from ..compiler.formats.legacy_modular_addition_factories import _integer
from ..compiler.formats.legacy_word_factories import _rename_program
from ..compiler.registers.component_adjoint import adjoint_component_program
from ..compiler.registers.component_graph import _namespace_helpers
from ..compiler.registers.layout.component_workspace import (
    allocate_word_function,
)
from ..core.ir.program import FunctionRecord, ProgramRecord
from ..core.ir.program.register_types import unsigned_register_type
from ..core.ir.program.registers import Register
from ..core.ir.program.signatures import Signature
from ..errors import SerializationError
from ._elliptic_curve_adjoint_library import _window_constructor_inverse


def _program(value: FunctionRecord | ProgramRecord) -> ProgramRecord:
    return value if isinstance(value, ProgramRecord) else ProgramRecord((value,))


def _known_inverse(
    record: ProgramRecord, name: str, registers: tuple[Register, ...] | None
) -> tuple[Register, ...]:
    expected = tuple(Signature(record.functions[0].registers or ()).adjoint())
    if registers is not None and registers != expected:
        raise SerializationError(
            f"Invalid original phase adjoint signature for {name!r}"
        )
    return expected


def _reverse_owned_calls(
    record: ProgramRecord, inverses: Mapping[str, ProgramRecord], name: str
) -> ProgramRecord:
    """Bind exact inverse owners by source call identity, never opaque shape."""
    functions = list(record.functions)
    targets: dict[str, str] = {}
    for index, (callee, inverse) in enumerate(inverses.items()):
        target = f"{name}_inverse_child_{index}"
        imported = _namespace_helpers(_rename_program(inverse, target), target)
        functions.extend(imported.functions)
        targets[callee] = target
    module = ProgramRecord(tuple(functions), physical_context=record.physical_context)
    return _rename_program(
        adjoint_component_program(module, targets, entry=record.functions[0].name), name
    )


def _stored_child(record: ProgramRecord, entry: str) -> ProgramRecord:
    functions = {function.name: function for function in record.functions}
    pending = [entry]
    needed: set[str] = set()
    for name in pending:
        if name in needed:
            continue
        needed.add(name)
        pending.extend(
            op.callee
            for block in functions[name].blocks
            for op in block.operations
            if op.callee is not None
        )
    return ProgramRecord(
        (
            functions[entry],
            *(
                function
                for function in record.functions
                if function.name in needed and function.name != entry
            ),
        ),
        physical_context=record.physical_context,
    )


def phase_constructor_inverse(
    forward: ComponentFactory,
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
    *,
    stored: ProgramRecord | None = None,
) -> ProgramRecord:
    """Reverse the actual phase parent; no absent measurement body is invented."""
    record = (
        stored
        if stored is not None
        else _program(forward(name + "_forward", None, arguments))
    )
    expected = _known_inverse(record, name, registers)
    if not record.functions[0].blocks:
        return ProgramRecord((FunctionRecord(name, (), registers=expected),))
    width = _integer(arguments, "n")
    window = _integer({"window": arguments.get("add_window_size", 1)}, "window")
    multiplication = _integer({"window": arguments.get("mul_window_size", 1)}, "window")
    point = arguments["point"]
    assert (
        isinstance(point, AffinePointArgument)
        and type(width) is int
        and type(window) is int
    )
    points = phase_addition_points(
        width, window, ECPoint(point.x, point.y, point.mod, point.curve_a)
    )
    calls = record.functions[0].blocks[0].operations
    if len(calls) != width + len(points) + 1:
        raise SerializationError("Invalid original phase call ownership")
    functions = {function.name: function for function in record.functions}
    declared: dict[str, ProgramRecord] = {}
    bases = x_basis_vector_factories()
    effect = _program(
        bases["qualtran.bloqs.basic_gates.x_basis.PlusEffect"]("plus_effect", None, {})
    )
    for call in calls[:width]:
        declared[call.callee or ""] = effect
    for index, current in enumerate(points):
        fields: dict[str, ResolvedArgument] = {
            "n": width,
            "R": AffinePointArgument(
                current.x, current.y, current.mod, current.curve_a
            ),
        }
        if window != 1:
            fields.update(add_window_size=window, mul_window_size=multiplication)
        actual = functions[calls[width + index].callee or ""]
        child = _stored_child(record, actual.name)
        if not actual.blocks:
            inverse = ProgramRecord(
                (
                    FunctionRecord(
                        f"point_{index}_inverse",
                        (),
                        registers=tuple(Signature(actual.registers or ()).adjoint()),
                    ),
                )
            )
        else:

            def owned_child(
                child_name: str,
                child_registers: tuple[Register, ...] | None,
                child_arguments: Mapping[str, ResolvedArgument],
                *,
                stored_child: ProgramRecord = child,
            ) -> ProgramRecord:
                return _rename_program(stored_child, child_name)

            inverse = _program(
                _window_constructor_inverse(
                    owned_child, f"point_{index}_inverse", None, fields
                )
            )
        declared[actual.name] = inverse
    terminal = functions[calls[-1].callee or ""]
    if terminal.blocks:
        raise SerializationError(
            "Original Fourier-measurement body must remain unavailable"
        )
    declared[terminal.name] = ProgramRecord(
        (
            FunctionRecord(
                "inverse_measure_qft",
                (),
                registers=tuple(Signature(terminal.registers or ()).adjoint()),
            ),
        )
    )
    return _reverse_owned_calls(record, declared, name)


def double_phase_constructor_inverse(
    forward: ComponentFactory,
    phase_forward: ComponentFactory,
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> ProgramRecord:
    """Consume the original raw states after reversed phases and dirty allocation."""
    record = _program(forward(name + "_forward", None, arguments))
    _known_inverse(record, name, registers)
    width = _integer(arguments, "n")
    base = arguments["base_point"]
    key = arguments["public_key"]
    assert isinstance(base, AffinePointArgument) and isinstance(
        key, AffinePointArgument
    )
    calls = record.functions[0].blocks[0].operations
    if len(calls) != 6:
        raise SerializationError("Invalid original double-phase call ownership")
    functions = {function.name: function for function in record.functions}
    declared: dict[str, ProgramRecord] = {}
    states = basis_vector_factories()
    for index, value in enumerate((base.x, base.y)):
        fields: dict[str, ResolvedArgument] = {"bitsize": width, "val": value}
        inverse = _program(
            states["qualtran.bloqs.basic_gates.z_basis.IntEffect"](
                f"initial_{index}_effect", None, fields
            )
        )
        actual = functions[calls[index].callee or ""]
        declared[actual.name] = inverse
    options: dict[str, ResolvedArgument] = {
        "n": width,
        "add_window_size": arguments.get("add_window_size", 1),
        "mul_window_size": arguments.get("mul_window_size", 1),
    }
    for index, point in enumerate((base, key)):
        actual = functions[calls[index + 2].callee or ""]
        inverse = _program(
            phase_constructor_inverse(
                phase_forward,
                f"phase_{index}_inverse",
                None,
                {**options, "point": point},
                stored=_stored_child(record, actual.name),
            )
        )
        declared[actual.name] = inverse
    dtype = unsigned_register_type(width)
    allocation = ProgramRecord((allocate_word_function("dirty_allocate", dtype, True),))
    for call in calls[4:]:
        declared[call.callee or ""] = allocation
    return _reverse_owned_calls(record, declared, name)
