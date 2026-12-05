"""Value-bearing declarations retain basis identity without execution bodies."""

from dataclasses import replace

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import sympy
except ModuleNotFoundError as _reference_import_error:
    unavailable_reference(_reference_import_error)

from flagquantum.core.ir.program import (
    BlockRecord,
    FunctionRecord,
    ProgramRecord,
    verify_program_record,
)
from flagquantum.core.ir.program.model import BasisVectorDescriptor
from flagquantum.core.ir.program.physical import IsingContext
from flagquantum.core.ir.program.physical_codec import native_program_to_dict
from flagquantum.core.ir.program.register_types import opaque_register_type
from flagquantum.core.ir.program.registers import Register, RegisterSide
from flagquantum.errors import SerializationError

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


@pytest.mark.parametrize(
    "value, width, message",
    (
        (-1, 3, "`val` must be positive"),
        (8, 3, "`val` is too big for bitsize 3"),
        (4.0, 2, "`val` is too big for bitsize 2"),
        (1, 0, "`val` is too big for bitsize 0"),
    ),
)
def test_basis_descriptor_rejects_out_of_range_concrete_values(
    value: int | float, width: int, message: str
) -> None:
    function = FunctionRecord(
        "basis",
        (),
        registers=(
            Register("val", opaque_register_type(width), side=RegisterSide.RIGHT),
        ),
        basis_vector=BasisVectorDescriptor(value),
    )
    assert any(
        item.message == message
        for item in verify_program_record(ProgramRecord((function,)))
    )


def test_symbolic_width_descriptor_retains_unchecked_source_value() -> None:
    width = sympy.Integer(3)
    function = FunctionRecord(
        "basis",
        (),
        registers=(
            Register("val", opaque_register_type(width), side=RegisterSide.RIGHT),
        ),
        basis_vector=BasisVectorDescriptor(8),
    )
    assert verify_program_record(ProgramRecord((function,))) == ()


def test_physical_json_codec_refuses_unrepresented_basis_declarations() -> None:
    basis = FunctionRecord(
        "main",
        (),
        registers=(Register("val", opaque_register_type(2), side=RegisterSide.RIGHT),),
        basis_vector=BasisVectorDescriptor(1),
    )
    context = IsingContext(("a", "b"), "1", "left_associated", "nayak_ising", "1")
    record = ProgramRecord((basis,), physical_context=context)
    with pytest.raises(SerializationError, match="does not serialize logical basis"):
        native_program_to_dict(record)
