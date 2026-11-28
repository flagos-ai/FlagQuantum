"""Retain repeated generic inverse controls and actual directional refusals."""

from importlib import import_module

import pytest

from tests._reference_dependencies import unavailable_reference

try:
    import_module("cirq")
    from qualtran import DecomposeTypeError, QUInt
    from qualtran.bloqs.arithmetic.addition import Add
    from qualtran.bloqs.arithmetic.controlled_addition import CAdd
except ModuleNotFoundError as error:
    unavailable_reference(error)

from flagquantum.compiler.registers.arithmetic.additional_inverse_control_component import (
    additional_inverse_controlled_addition_program,
    controlled_inverse_addition_program,
)
from flagquantum.core.ir.program import verify_program_record
from flagquantum.core.ir.program.register_types import unsigned_register_type
from tests.unit.test_component_hierarchy_control import compare_layers
from tests.unit.test_multi_control_component import atomic_leaves
from tests.unit.test_nested_controlled_constant_component import (
    frozen_sources as frozen_sources,
)

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("width", (1, 2, 3))
@pytest.mark.parametrize("control_count", (2, 3))
@pytest.mark.parametrize("cv", (None, 0, 1))
def test_inverse_addition_full_available_call_layers(
    width: int, control_count: int, cv: int | None
) -> None:
    left, right = unsigned_register_type(width), unsigned_register_type(width + 1)
    if cv is None:
        source = Add(QUInt(width), QUInt(width + 1)).adjoint()
        record = controlled_inverse_addition_program(
            left, right, control_count=control_count
        )
    else:
        source = CAdd(QUInt(width), QUInt(width + 1), cv=cv).adjoint()
        record = additional_inverse_controlled_addition_program(
            left, right, control_value=cv, control_count=control_count
        )
    for _ in range(control_count):
        source = source.controlled()
    assert verify_program_record(record) == ()
    pairs = compare_layers(record, source, atomic_leaves(record))
    functions = {function.name: function for function in record.functions}
    declarations = [
        child for name, child in pairs.items() if not functions[name].blocks
    ]
    assert declarations
    for child in declarations:
        with pytest.raises(DecomposeTypeError, match="non-thru"):
            child.decompose_bloq()
