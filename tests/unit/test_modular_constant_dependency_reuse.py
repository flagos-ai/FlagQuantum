"""One scaled construction reuses its exact modular-add dependency bodies."""

import pytest

from flagquantum.compiler.registers.modular import scaled_modular_addition_component
from flagquantum.compiler.registers.modular.controlled_modular_addition_component import (
    controlled_modular_addition_program,
)
from flagquantum.core.ir.program import ProgramRecord
from flagquantum.core.ir.program.registers import RegisterType

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("scale", [0, 1, -2, 4])
def test_scaled_dependency_constructed_once_per_direction(
    monkeypatch: pytest.MonkeyPatch, adjoint: bool, scale: int
) -> None:
    owner = scaled_modular_addition_component
    calls: list[bool] = []

    def construct(
        dtype: RegisterType, modulus: int, *, adjoint: bool = False
    ) -> ProgramRecord:
        calls.append(adjoint)
        return controlled_modular_addition_program(dtype, modulus, adjoint=adjoint)

    monkeypatch.setattr(owner, "controlled_modular_addition_program", construct)
    record = owner.scaled_modular_addition_program(4, 5, scale, adjoint=adjoint)
    assert record.functions[0].blocks
    assert calls == ([False, True] if adjoint else [False])
    # The dependency lifetime ends with this invocation.
    assert owner.scaled_modular_addition_program(4, 5, scale, adjoint=adjoint) == record
    assert calls == ([False, True] if adjoint else [False]) * 2
