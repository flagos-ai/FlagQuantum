"""Exact multiplication adjoints retain their already constructed source bodies."""

import pytest

from flagquantum.compiler.registers.modular import (
    modular_multiplication_component as owner,
)
from flagquantum.compiler.registers.modular.scaled_modular_addition_component import (
    _scaled_modular_addition_program,
)
from flagquantum.core.ir.program import ProgramRecord
from flagquantum.core.ir.program.register_types import unsigned_register_type

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("adjoint", [False, True])
def test_multiplication_constructs_each_scale_once_per_direction(
    monkeypatch: pytest.MonkeyPatch, adjoint: bool
) -> None:
    original = _scaled_modular_addition_program
    calls: list[tuple[int, bool]] = []

    def construct(
        width: int,
        modulus: int,
        scale: int,
        *,
        adjoint: bool = False,
        addition_bodies: dict[bool, ProgramRecord] | None = None,
    ) -> ProgramRecord:
        calls.append((scale, adjoint))
        return original(
            width, modulus, scale, adjoint=adjoint, addition_bodies=addition_bodies
        )

    monkeypatch.setattr(owner, "_scaled_modular_addition_program", construct)
    record = owner.modular_multiplication_program(
        unsigned_register_type(2), 3, 2, adjoint=adjoint
    )
    assert record.functions[0].blocks
    expected = [(2, False), (-2, False)]
    if adjoint:
        expected.extend([(2, True), (-2, True)])
    assert calls == expected
    assert (
        owner.modular_multiplication_program(
            unsigned_register_type(2), 3, 2, adjoint=adjoint
        )
        == record
    )
    assert calls == expected * 2
