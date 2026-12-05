"""Literal scalar and shaped traversal of the frozen testing helper."""

from types import SimpleNamespace
from typing import Any

import pytest
from flagquantum_validation._wire_symbols import assert_register_wire_symbols

from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register
from flagquantum.drawer.registers.register_score import RegisterStep
from flagquantum.drawer.registers.register_score_data import SymbolClass
from flagquantum.drawer.symbols.hadamard_symbols import hadamard_qubit_symbol

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("shape", ((), (2,), (2, 3), (2, 0), (0,)))
@pytest.mark.parametrize("extra", (False, True))
def test_complete_source_traversal_and_surplus_expectations(
    shape: tuple[int, ...], extra: bool
) -> None:
    from qualtran import QBit
    from qualtran import Register as SourceRegister
    from qualtran.drawing import TextBox
    from qualtran.testing import assert_wire_symbols_match_expected

    source_register = SourceRegister("q", QBit(), shape=shape)
    register = Register("q", quantum_bit_type(), shape)
    source_calls: list[tuple[int, ...]] = []
    native_calls: list[tuple[int, ...]] = []

    def original(reg: Any, index: tuple[int, ...]) -> Any:
        assert reg is source_register
        source_calls.append(index)
        return TextBox(str(index))

    def native(
        step: RegisterStep, reg: Register | None, index: tuple[int, ...] | None
    ) -> tuple[SymbolClass, dict[str, str | int | bool]]:
        assert reg is register and index is not None
        native_calls.append(index)
        return "TextBox", {"text": str(index)}

    indices = tuple(register.all_idxs()) if shape else ((0,),)
    expected = [str(index) for index in indices] + (["unused"] if extra else [])
    source = SimpleNamespace(signature=(source_register,), wire_symbol=original)
    assert_wire_symbols_match_expected(source, expected)
    assert_register_wire_symbols((register,), RegisterStep("fixture"), native, expected)
    assert native_calls == source_calls == list(indices)


def test_existing_drawer_records_and_source_text_diagnostics() -> None:
    from qualtran.bloqs.basic_gates import Hadamard
    from qualtran.drawing import TextBox
    from qualtran.testing import assert_wire_symbols_match_expected

    source = Hadamard()
    registers = (Register("q", quantum_bit_type()),)
    step = RegisterStep("H")
    assert_wire_symbols_match_expected(source, [TextBox("H")])
    assert_register_wire_symbols(
        registers, step, hadamard_qubit_symbol, [("TextBox", {"text": "H"})]
    )
    for expected in (["wrong"], []):
        with pytest.raises((AssertionError, IndexError)) as original:
            assert_wire_symbols_match_expected(source, expected)
        with pytest.raises(type(original.value)) as native:
            assert_register_wire_symbols(
                registers, step, hadamard_qubit_symbol, expected
            )
        assert str(native.value) == str(original.value)
    with pytest.raises(AssertionError, match="does not match expected"):
        assert_register_wire_symbols(
            registers, step, hadamard_qubit_symbol, [("TextBox", {"text": "X"})]
        )
