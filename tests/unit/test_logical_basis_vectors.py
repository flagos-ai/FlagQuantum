"""Logical vector construction preserves values, ports and exact adjoints."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import sympy

from flagquantum.compiler.registers.component_adjoint import _adjoint_register_view
from flagquantum.compiler.registers.component_basis_vectors import (
    integer_basis_function,
)
from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
from flagquantum.compiler.registers.component_classical_vectors import (
    _add_classical_bras,
    _add_classical_kets,
)
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir.program import ProgramRecord, ValueRef, verify_program_record
from flagquantum.core.ir.program.register_types import opaque_register_type
from flagquantum.core.ir.program.registers import Register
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
    for width in (0, sympy.Symbol("n", integer=True, positive=True)):
        function = integer_basis_function("state", opaque_register_type(width), 0)
        assert function.basis_vector is not None
        assert function.basis_vector.value == 0
        assert not function.blocks
        assert not verify_program_record(ProgramRecord((function,)))
