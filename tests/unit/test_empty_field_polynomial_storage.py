"""Empty source polynomial views retain typed metadata and physical spectators."""

# Optional comparison dependencies must be checked before dependent imports.
from dataclasses import replace

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import numpy as np
except ModuleNotFoundError as error:
    unavailable_reference(error)
pytest.importorskip("qualtran")
import sympy
import torch
from qualtran import QGF, QGFPoly
from qualtran.bloqs.gf_poly_arithmetic.gf_poly_split_and_join import GFPolySplit

from examples.algorithms.binary_field_arithmetic import FieldOperation
from flagquantum import Circuit
from flagquantum.compiler.registers.finite_field.field_polynomial_component import (
    field_polynomial_component_declaration,
    field_polynomial_component_program,
)
from flagquantum.compiler.registers.finite_field.field_polynomial_layout import (
    FieldPolynomialLayout,
)
from flagquantum.compiler.registers.finite_field.polynomial_addition_component import (
    field_polynomial_addition_program,
    logical_field_polynomial_addition_program,
)
from flagquantum.compiler.registers.layout.register_binding import bind_register_program
from flagquantum.core.ir.program import verify_program_record
from flagquantum.core.ir.program.register_verifier import (
    executable_register_width,
    logical_classical_register_width,
    logical_register_width,
)
from flagquantum.core.types.registers import RegisterType
from flagquantum.simulation.encoding.finite_field_encoding import FiniteFieldEncoding

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("p,m", ((2, 1), (2, 3), (3, 1), (5, 1), (3, 2)))
@pytest.mark.parametrize("reverse", (False, True))
def test_empty_source_view_and_native_append(p: int, m: int, reverse: bool) -> None:
    field = FiniteFieldEncoding(p, m).register_type()
    packed = RegisterType(
        "finite_field_polynomial",
        0,
        parameters=(("polynomial_degree", -1),) + field.parameters,
    )
    assert executable_register_width(packed) == 0
    source = GFPolySplit(QGFPoly(-1, QGF(p, m)))
    if reverse:
        source = source.adjoint()
    width = executable_register_width(field)
    sdk_input = np.empty((0, width) if reverse else (0,), dtype=object)
    operation, outputs = source.as_cirq_op(None, reg=sdk_input)
    assert operation is None and outputs["reg"].size == 0
    layout = FieldPolynomialLayout(-1, width)
    assert layout.split(()) == () and layout.join(()) == ()
    program = field_polynomial_component_program(
        layout,
        field,
        reverse=reverse,
        packed_dtype=packed,
    )
    assert verify_program_record(program) == ()
    assert program.functions[0].registers is not None
    assert [
        (r.name, r.bitsize, r.shape, r.side.value)
        for r in program.functions[0].registers
    ] == [(r.name, r.bitsize, r.shape, r.side.value) for r in source.signature]
    inputs = () if reverse else ((),)
    bound = bind_register_program(program, inputs, borrowed=(0,))
    assert bound.outputs == (((),) if reverse else ())
    assert bound.circuit.instructions == () and bound.events == ()
    assert bound.classical_outputs == ()
    state = torch.tensor([1, 2j, -3j, 4], dtype=torch.complex128)
    state /= state.norm()
    actual = (
        Circuit(2, inputs=state, dtype=torch.complex128)
        .append(FieldOperation(2, bound.circuit.instructions))
        .state()
        .flatten()
    )
    torch.testing.assert_close(actual, state, atol=0, rtol=0)
    with pytest.raises(ValueError):
        bind_register_program(program, inputs)


def test_empty_storage_validates_coefficients_and_preserves_classical_boundary() -> (
    None
):
    field = FiniteFieldEncoding(2, 3).register_type()
    packed = RegisterType(
        "finite_field_polynomial",
        0,
        parameters=(("polynomial_degree", -1),) + field.parameters,
    )
    for invalid in (
        replace(packed, quantum_bits=1),
        replace(packed, parameters=(("polynomial_degree", -2),) + field.parameters),
        replace(packed, parameters=(("polynomial_degree", -1), ("order", 8))),
        replace(field, quantum_bits=0),
    ):
        with pytest.raises(ValueError):
            logical_register_width(invalid)
    classical = replace(
        packed,
        parameters=(("storage", "classical"),) + packed.parameters,
    )
    with pytest.raises(ValueError):
        logical_classical_register_width(classical)
    m = sympy.Symbol("m", integer=True, positive=True)
    symbolic = RegisterType(
        "finite_field",
        m,
        parameters=(("characteristic", 2), ("degree", m), ("order", 2**m)),
    )
    declaration = field_polynomial_component_declaration(-1, symbolic)
    assert verify_program_record(declaration) == ()


def test_empty_addition_keeps_logical_calls_and_source_physical_failure() -> None:
    try:
        import cirq
    except ModuleNotFoundError as error:
        unavailable_reference(error)
    from qualtran.bloqs.gf_poly_arithmetic.gf2_poly_add import GF2PolyAdd

    source = GF2PolyAdd(QGFPoly(-1, QGF(2, 1)))
    body = source.decompose_bloq()
    assert len(body.bloq_instances) == 4
    assert not tuple(body.to_cirq_circuit().all_operations())
    operation, _ = source.as_cirq_op(
        cirq.SimpleQubitManager(),
        f_x=np.empty(0, dtype=object),
        g_x=np.empty(0, dtype=object),
    )
    with pytest.raises(ValueError, match="not enough values to unpack"):
        cirq.Circuit(operation).unitary(qubit_order=(cirq.LineQubit(0),))
    field = FiniteFieldEncoding(2, 1).register_type()
    packed = RegisterType(
        "finite_field_polynomial",
        0,
        parameters=(("polynomial_degree", -1),) + field.parameters,
    )
    logical_field = replace(field, parameters=field.parameters[:3])
    logical_packed = replace(
        packed, parameters=(("polynomial_degree", -1),) + logical_field.parameters
    )
    logical = logical_field_polynomial_addition_program(
        -1, logical_field, logical_packed
    )
    assert verify_program_record(logical) == ()
    root = logical.functions[0]
    assert sum(op.opcode == "call" for op in root.blocks[0].operations) == 4
    with pytest.raises(ValueError):
        field_polynomial_addition_program(
            FieldPolynomialLayout(-1, 1),
            field,
            constants=(0,),
        )
