"""Grouped predicate presentation follows the unchanged source callback."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from functools import partial

import pytest

from flagquantum.core.types.registers import Register, RegisterSide, RegisterType
from flagquantum.drawer.registers.register_score import RegisterStep
from flagquantum.drawer.symbols.control_symbols import control_predicate_qubit_symbol
from tests.unit.test_register_control_predicate import (
    CASES,
    ControlCase,
    control_fixture,
)

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("erase", [False, True])
def test_grouped_predicate_symbols_match_every_source_port(
    case: ControlCase, erase: bool
) -> None:
    from qualtran.bloqs.mcmt.ctrl_spec_and import CtrlSpecAnd

    spec, patterns, _ = control_fixture(case)
    source = CtrlSpecAnd(spec)
    if erase:
        source = source.adjoint()
    callback = partial(
        control_predicate_qubit_symbol,
        values=tuple(p.values for p in patterns),
        uncompute=erase,
    )
    step = RegisterStep("predicate")
    for old in (None, *source.signature):
        indices = (None,) if old is None else tuple(old.all_idxs())
        register = (
            None
            if old is None
            else Register(
                old.name,
                RegisterType("opaque", old.bitsize),
                old.shape,
                RegisterSide(old.side.value),
            )
        )
        for index in indices:
            expected = source.wire_symbol(old, index or ()).json_dict()
            assert callback(step, register, index) == (
                expected["symb_cls"],
                expected["symb_attributes"],
            )
