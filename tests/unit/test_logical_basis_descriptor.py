"""Value-bearing declarations retain basis identity without execution bodies."""

from dataclasses import replace

import pytest
import sympy

from flagquantum.core.ir.program import (
    BlockRecord,
    FunctionRecord,
    ProgramRecord,
    verify_program_record,
)
from flagquantum.core.ir.program.model import BasisVectorDescriptor
from flagquantum.core.ir.program.register_types import opaque_register_type
from flagquantum.core.ir.program.registers import Register, RegisterSide

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", (0, 0.5, sympy.Symbol("v")))
@pytest.mark.parametrize(
    "width", (0, 3, sympy.Symbol("n", integer=True, positive=True))
)
@pytest.mark.parametrize("state", (False, True))
def test_basis_declaration_identity_and_copy(
    value: int | float | sympy.Expr, width: int | sympy.Expr, state: bool
) -> None:
    descriptor = BasisVectorDescriptor(value, state)
    function = FunctionRecord(
        "basis",
        (),
        registers=(
            Register(
                "val",
                opaque_register_type(width),
                side=RegisterSide.RIGHT if state else RegisterSide.LEFT,
            ),
        ),
        basis_vector=descriptor,
    )
    assert not verify_program_record(ProgramRecord((function,)))
    assert replace(function, name="copy").basis_vector == descriptor
    assert hash(function) == hash(replace(function))
    assert function != replace(function, basis_vector=None)
    assert verify_program_record(
        ProgramRecord((replace(function, blocks=(BlockRecord("entry"),)),))
    )
    port = function.registers[0] if function.registers else None
    assert port is not None
    for invalid in (
        Register("other", port.dtype, side=port.side),
        Register("val", port.dtype),
        Register("val", port.dtype, side=port.side, shape=(1,)),
    ):
        assert verify_program_record(
            ProgramRecord((replace(function, registers=(invalid,)),))
        )


def test_unannotated_hash_retains_previous_contract() -> None:
    function = FunctionRecord("plain", ())
    assert hash(function) == hash(("plain", (), "entry"))
    ports = (Register("val", opaque_register_type(3)),)
    assert hash(replace(function, registers=ports)) == hash(
        ("plain", (), "entry", ports)
    )
