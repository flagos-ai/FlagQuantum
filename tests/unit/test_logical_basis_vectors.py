"""Logical vector construction preserves values, ports and exact adjoints."""

from collections import Counter
from dataclasses import replace

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import numpy as np
    import sympy
except ModuleNotFoundError as _reference_import_error:
    unavailable_reference(_reference_import_error)

from flagquantum.compiler.registers.component_adjoint import _adjoint_register_view
from flagquantum.compiler.registers.component_basis_vectors import (
    integer_basis_function,
)
from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
from flagquantum.compiler.registers.component_classical_vectors import (
    _add_classical_bras,
    _add_classical_kets,
)
from flagquantum.compiler.registers.component_graph import copy_component_program
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir.program import ProgramRecord, ValueRef, verify_program_record
from flagquantum.core.ir.program.register_types import opaque_register_type
from flagquantum.core.ir.program.registers import Register, RegisterSide
from flagquantum.core.ir.program.signatures import Signature

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("value", (0.5, sympy.Symbol("v", integer=True)))
@pytest.mark.parametrize("shape", ((), (2,), (1, 2)))
def test_complete_ket_bra_traversal_and_refused_execution(
    value: float | sympy.Expr, shape: tuple[int, ...]
) -> None:
    from qualtran import BloqBuilder, QUInt
    from qualtran import Register as SourceRegister
    from qualtran.simulation.xcheck_classical_quimb import (
        _add_classical_bras as source_bras,
    )
    from qualtran.simulation.xcheck_classical_quimb import (
        _add_classical_kets as source_kets,
    )

    source = BloqBuilder()
    original_port = SourceRegister("x", QUInt(3), shape)
    values = {"x": np.full(shape, value, dtype=object) if shape else value}
    original_bindings = source_kets(source, (original_port,), values)
    source_bras(source, (original_port,), values, original_bindings)
    original = source.finalize()
    native = ComponentProgramBuilder(Signature(()))
    port = Register("x", opaque_register_type(3), shape)
    bindings = _add_classical_kets(native, (port,), values, "v_")
    _add_classical_bras(native, (port,), values, bindings, "v_")
    record = native.finalize({})
    assert not verify_program_record(record)
    assert len(record.functions[0].blocks[0].operations) == len(original.bloq_instances)
    for definition in record.functions[1:]:
        descriptor = definition.basis_vector
        assert descriptor is not None and descriptor.value == value
        inverse = _adjoint_register_view(definition, "inverse")
        assert inverse.basis_vector == replace(descriptor, state=not descriptor.state)
        assert _adjoint_register_view(inverse, definition.name) == definition
        assert not verify_program_record(ProgramRecord((inverse,)))
    from flagquantum.compiler.formats.legacy_basis_vector_factories import (
        basis_vector_factories,
    )
    from flagquantum.compiler.formats.legacy_component_export import (
        component_library_from_program,
    )
    from flagquantum.compiler.formats.legacy_component_library import (
        ComponentDeclaration,
    )
    from flagquantum.compiler.formats.legacy_component_resolution import (
        resolve_component_program,
    )

    declarations = {record.functions[0].name: ComponentDeclaration("fixture")}
    for definition in record.functions[1:]:
        descriptor = definition.basis_vector
        assert descriptor is not None
        declarations[definition.name] = ComponentDeclaration(
            "qualtran.bloqs.basic_gates.z_basis.Int"
            + ("State" if descriptor.state else "Effect")
        )
    library = component_library_from_program(
        record, record.functions[0].name, declarations
    )
    restored = resolve_component_program(library, 0, basis_vector_factories())

    def call_edges(module: ProgramRecord) -> Counter[tuple[object, object]]:
        definitions = {function.name: function for function in module.functions}
        producers: dict[ValueRef, object] = {}
        edges: Counter[tuple[object, object]] = Counter()
        for operation in module.functions[0].blocks[0].operations:
            descriptor = definitions[operation.callee or ""].basis_vector
            for operand in operation.operands:
                edges[(producers[operand], descriptor)] += 1
            producers.update((result, descriptor) for result in operation.results)
        return edges

    assert call_edges(restored) == call_edges(record)
    with pytest.raises(ValueError, match="requires component bodies"):
        bind_register_program(record, ())


def test_symbolic_width_and_empty_declarations_keep_values() -> None:
    for width in (
        0,
        sympy.Integer(3),
        sympy.Symbol("n", integer=True, positive=True),
    ):
        function = integer_basis_function("state", opaque_register_type(width), 0)
        assert function.basis_vector is not None
        assert function.basis_vector.value == 0
        assert not function.blocks
        assert not verify_program_record(ProgramRecord((function,)))
        output = Register("val", opaque_register_type(width), side=RegisterSide.RIGHT)
        source = ComponentProgramBuilder(Signature((output,)), (function,), name="main")
        call = source.call_dict(function.name, {})
        source_record = source.finalize({"val": call["val"]})
        copied = copy_component_program(source_record)
        copied_child = next(item for item in copied.functions if item.name != "main")
        assert copied_child.basis_vector == function.basis_vector
        assert copied_child.registers == function.registers
        assert not copied_child.blocks


@pytest.mark.parametrize(
    ("value", "width"),
    ((0, 0), (sympy.Symbol("v"), 3), (0.5, sympy.Symbol("n"))),
)
def test_logical_basis_component_library_roundtrip(
    value: int | float | sympy.Expr, width: int | sympy.Expr
) -> None:
    from flagquantum.compiler.formats.legacy_basis_vector_factories import (
        basis_vector_factories,
    )
    from flagquantum.compiler.formats.legacy_component_export import (
        component_library_from_program,
    )
    from flagquantum.compiler.formats.legacy_component_library import (
        ComponentDeclaration,
        deserialize_component_library,
        serialize_component_library,
    )
    from flagquantum.compiler.formats.legacy_component_resolution import (
        resolve_component_program,
    )

    function = integer_basis_function("state", opaque_register_type(width), value)
    output = Register("val", opaque_register_type(width), side=RegisterSide.RIGHT)
    builder = ComponentProgramBuilder(Signature((output,)), (function,), name="main")
    call = builder.call_dict(function.name, {})
    record = builder.finalize({"val": call["val"]})
    library = component_library_from_program(
        record,
        "main",
        {
            "main": ComponentDeclaration("fixture"),
            function.name: ComponentDeclaration(
                "qualtran.bloqs.basic_gates.z_basis.IntState"
            ),
        },
    )
    encoded = serialize_component_library(library)
    decoded = deserialize_component_library(encoded)
    assert serialize_component_library(decoded) == encoded
    restored = resolve_component_program(decoded, 0, basis_vector_factories())
    child = next(item for item in restored.functions if item.name != "main")
    assert child.basis_vector == function.basis_vector
    assert child.registers == function.registers
    assert not child.blocks


@pytest.mark.parametrize(
    ("value", "width", "message"),
    (
        (-1, 3, "`val` must be positive"),
        (8, 3, "`val` is too big for bitsize 3"),
        (-0.5, 3, "`val` must be positive"),
        (4.0, 2, "`val` is too big for bitsize 2"),
        (1, 0, "`val` is too big for bitsize 0"),
    ),
)
def test_concrete_width_preserves_source_constructor_range_rejection(
    value: int | float, width: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        integer_basis_function("invalid", opaque_register_type(width), value)


@pytest.mark.parametrize(
    ("value", "width"),
    (
        (0.5, 2),
        (3.0, 2),
        (sympy.Integer(8), 3),
        (-1, sympy.Symbol("n", integer=True, positive=True)),
        (sympy.Symbol("value", integer=True), 2),
    ),
)
def test_source_constructor_range_checks_wait_for_symbolic_operands(
    value: int | float | sympy.Expr, width: int | sympy.Expr
) -> None:
    function = integer_basis_function("deferred", opaque_register_type(width), value)
    assert function.basis_vector is not None
    assert function.basis_vector.value == value
    assert not verify_program_record(ProgramRecord((function,)))


@pytest.mark.parametrize("dtype", (np.float16, np.float32, np.float64))
def test_classical_float_arrays_preserve_numeric_values_as_declarations(
    dtype: type[np.float16] | type[np.float32] | type[np.float64],
) -> None:
    value = np.asarray([0.5], dtype=dtype)
    builder = ComponentProgramBuilder(Signature(()))
    bindings = _add_classical_kets(
        builder,
        (Register("x", opaque_register_type(2), shape=(1,)),),
        {"x": value},
        "float_",
    )
    _add_classical_bras(
        builder,
        (Register("x", opaque_register_type(2), shape=(1,)),),
        {"x": value},
        bindings,
        "float_",
    )
    result = builder.finalize({})
    declaration = result.functions[1]
    assert isinstance(bindings["x"], np.ndarray)
    assert declaration.basis_vector is not None
    assert declaration.basis_vector.value == float(value[0])
    assert bindings["x"].shape == (1,)


def test_symbolic_width_keeps_a_concrete_overflow_as_a_source_declaration() -> None:
    width = sympy.Symbol("n", integer=True, positive=True)
    function = integer_basis_function("wide", opaque_register_type(width), 8)
    assert function.basis_vector is not None
    assert function.basis_vector.value == 8


@pytest.mark.parametrize("value", (0.0, 1.0, sympy.Integer(0), sympy.Integer(1)))
@pytest.mark.parametrize("state", (False, True))
def test_one_bit_numeric_basis_uses_existing_exact_loader(
    value: float | sympy.Expr, state: bool
) -> None:
    import torch
    from qualtran.bloqs.basic_gates import IntEffect, IntState

    from tests.unit.measurement_checks import forced_branch

    original = IntState(value, 1) if state else IntEffect(value, 1)
    original.decompose_bloq()
    function = integer_basis_function(
        "numeric", opaque_register_type(1), value, state=state
    )
    assert function == integer_basis_function(
        "numeric", opaque_register_type(1), int(value), state=state
    )
    bound = bind_register_program(
        ProgramRecord((function,)),
        () if state else ((0,),),
        entry="numeric",
        clean=(0,) if state else (),
        allow_workspace_outputs=state,
        input_ownership=() if state else ((0, False),),
    )
    initial = torch.zeros(2, dtype=torch.complex128)
    initial[0 if state else int(value)] = torch.tensor(1j, dtype=torch.complex128)
    expected = torch.zeros_like(initial)
    expected[int(value) if state else 0] = torch.tensor(1j, dtype=torch.complex128)
    torch.testing.assert_close(
        forced_branch(initial, bound.circuit.instructions, ()), expected
    )
    assert [gate.name for gate in bound.circuit.instructions] == (
        ["x"] if value == 1 else []
    )
    assert bound.outputs == (((0,),) if state else ())
