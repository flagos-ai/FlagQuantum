"""Compare repeated modular addition roots and source-only forward failures."""

from importlib import import_module
from typing import Any

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import_module("cirq")
    from qualtran import DecomposeTypeError, QUInt
    from qualtran.bloqs.mod_arithmetic.mod_addition import CModAdd, ModAdd
except ModuleNotFoundError as error:
    unavailable_reference(error)

from flagquantum.compiler.registers.arithmetic.constant_addition_component import (
    constant_addition_program,
)
from flagquantum.compiler.registers.component_definition_match import (
    matches_component_definition,
)
from flagquantum.compiler.registers.modular.additional_control_component import (
    additional_modular_addition_program,
)
from flagquantum.core.ir.program import verify_program_record
from flagquantum.core.ir.program.register_types import (
    montgomery_register_type,
    unsigned_register_type,
)
from tests.unit.test_component_hierarchy_control import compare_layers
from tests.unit.test_ecc_symbolic_multiplication_window import _reachable
from tests.unit.test_multi_control_component import atomic_leaves
from tests.unit.test_nested_controlled_constant_component import base_for_always
from tests.unit.test_nested_modular_control_dependencies import (
    frozen_sources as frozen_sources,
)

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("width", (2, 3))
@pytest.mark.parametrize("cv", (None, 0, 1))
@pytest.mark.parametrize("inverse", (False, True))
def test_repeated_modular_addition_full_available_layers(
    width: int, cv: int | None, inverse: bool
) -> None:
    source: Any = ModAdd(width, 3) if cv is None else CModAdd(QUInt(width), 3, cv=cv)
    source = source.adjoint() if inverse else source
    source = source.controlled().controlled()
    dtype = (
        montgomery_register_type(width, 3)
        if cv is None
        else unsigned_register_type(width)
    )
    if cv is not None and not inverse:
        with pytest.raises(TypeError, match="integer scalar arrays"):
            source.decompose_bloq()
        with pytest.raises(ValueError, match="original nested forward CAdd"):
            additional_modular_addition_program(
                dtype, 3, control_value=cv, control_count=2
            )
        return
    record = additional_modular_addition_program(
        dtype, 3, control_value=cv, adjoint=inverse, control_count=2
    )
    assert verify_program_record(record) == ()
    record = _reachable(record, record.functions[0].name)
    terminals = atomic_leaves(record)
    for function in record.functions:
        if "constant_always" in function.name:
            assert function.registers is not None
            word = function.registers[0].dtype
            assert any(
                matches_component_definition(
                    record,
                    function.name,
                    base_for_always(
                        constant_addition_program(word, 0, adjoint=direction)
                    ),
                )
                for direction in (False, True)
            )
            terminals.add(function.name)
    pairs = compare_layers(record, source, terminals)
    assert len(record.functions[0].blocks[0].operations) == (17 if cv is None else 14)
    functions = {function.name: function for function in record.functions}
    for name, child in pairs.items():
        if not functions[name].blocks:
            with pytest.raises(DecomposeTypeError, match="non-thru"):
                child.decompose_bloq()


@pytest.mark.parametrize("width", (3,))
@pytest.mark.parametrize("cv", (None, 0, 1))
@pytest.mark.parametrize("inverse", (False, True))
def test_repeated_modular_subtraction_keeps_five_call_shell(
    width: int, cv: int | None, inverse: bool
) -> None:
    from qualtran.bloqs.mod_arithmetic.mod_subtraction import CModSub, ModSub

    from flagquantum.compiler.registers.modular.additional_control_component import (
        additional_modular_subtraction_program,
    )

    dtype = unsigned_register_type(width)
    source: Any = (
        ModSub(QUInt(width), 3) if cv is None else CModSub(QUInt(width), 3, cv=cv)
    )
    source = source.adjoint() if inverse else source
    source = source.controlled().controlled()
    record = additional_modular_subtraction_program(
        dtype, 3, control_value=cv, adjoint=inverse, control_count=2
    )
    assert verify_program_record(record) == ()
    record = _reachable(record, record.functions[0].name)
    terminals = atomic_leaves(record)
    for function in record.functions:
        if "constant_always" in function.name:
            assert function.registers is not None
            word = function.registers[0].dtype
            assert any(
                matches_component_definition(
                    record,
                    function.name,
                    base_for_always(
                        constant_addition_program(word, 0, adjoint=direction)
                    ),
                )
                for direction in (False, True)
            )
            terminals.add(function.name)
    pairs = compare_layers(record, source, terminals)
    assert len(record.functions[0].blocks[0].operations) == 5
    functions = {function.name: function for function in record.functions}
    for name, child in pairs.items():
        if not functions[name].blocks:
            if (
                not inverse
                and cv is not None
                and "unavailable_nested_forward_modular_addition" in name
            ):
                with pytest.raises(TypeError, match="integer scalar arrays"):
                    child.decompose_bloq()
            else:
                with pytest.raises(DecomposeTypeError, match="non-thru"):
                    child.decompose_bloq()
