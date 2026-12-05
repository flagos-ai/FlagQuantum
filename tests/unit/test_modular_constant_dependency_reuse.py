"""One scaled construction reuses its exact modular-add dependency bodies."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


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


@pytest.mark.parametrize("adjoint", [False, True])
def test_multiplication_shares_modular_add_body_across_scales(
    monkeypatch: pytest.MonkeyPatch, adjoint: bool
) -> None:
    from flagquantum.compiler.registers.modular.modular_multiplication_component import (
        modular_multiplication_program,
    )
    from flagquantum.core.ir.program.register_types import unsigned_register_type

    calls: list[bool] = []

    def construct(
        dtype: RegisterType, modulus: int, *, adjoint: bool = False
    ) -> ProgramRecord:
        calls.append(adjoint)
        return controlled_modular_addition_program(dtype, modulus, adjoint=adjoint)

    monkeypatch.setattr(
        scaled_modular_addition_component,
        "controlled_modular_addition_program",
        construct,
    )
    record = modular_multiplication_program(
        unsigned_register_type(2), 3, 2, adjoint=adjoint
    )
    expected = [False, True] if adjoint else [False]
    assert calls == expected
    assert (
        modular_multiplication_program(unsigned_register_type(2), 3, 2, adjoint=adjoint)
        == record
    )
    assert calls == expected * 2


@pytest.mark.parametrize("adjoint", [False, True])
def test_exponentiation_shares_modular_add_body_across_multipliers(
    monkeypatch: pytest.MonkeyPatch, adjoint: bool
) -> None:
    from flagquantum.compiler.registers.modular.modular_exponentiation_component import (
        modular_exponentiation_program,
    )

    calls: list[bool] = []

    def construct(
        dtype: RegisterType, modulus: int, *, adjoint: bool = False
    ) -> ProgramRecord:
        calls.append(adjoint)
        return controlled_modular_addition_program(dtype, modulus, adjoint=adjoint)

    monkeypatch.setattr(
        scaled_modular_addition_component,
        "controlled_modular_addition_program",
        construct,
    )
    record = modular_exponentiation_program(2, 3, 3, 2, adjoint=adjoint)
    expected = [False, True] if adjoint else [False]
    assert calls == expected
    assert modular_exponentiation_program(2, 3, 3, 2, adjoint=adjoint) == record
    assert calls == expected * 2
