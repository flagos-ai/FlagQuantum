"""Stored inverse arithmetic calls retain exact source primitive and feedback streams."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import pytest

from flagquantum.compiler.registers.modular.inversion.inverse_arithmetic_component import (
    inverse_arithmetic_program,
)
from tests.unit.inverse_component_checks import (
    bind_inverse_component,
    check_inverse_source,
)
from tests.unit.inverse_flag_checks import check_flag_channel
from tests.unit.measurement_checks import certified_and_channel_map

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("width", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("adjoint", [False, True])
def test_source_stream_operands_feedback_and_models(width: int, adjoint: bool) -> None:
    from qualtran.bloqs.mod_arithmetic.mod_division import _KaliskiIterationStep5

    source = _KaliskiIterationStep5(width)
    if adjoint:
        source = source.adjoint()
    check_inverse_source(inverse_arithmetic_program(width, adjoint=adjoint), source)


@pytest.mark.parametrize("width", [1, 2])
def test_all_logical_columns_complex_branches_and_restore(width: int) -> None:
    bound, _, data_width = bind_inverse_component(inverse_arithmetic_program(width))
    inverse, _, _ = bind_inverse_component(
        inverse_arithmetic_program(width, adjoint=True)
    )
    work_width = (
        max(
            w
            for g in (*bound.circuit.instructions, *inverse.circuit.instructions)
            for w in g.wires
        )
        + 1
        - data_width
    )
    count = 1 << data_width
    mask = (1 << width) - 1
    outputs = []
    for raw in range(count):
        u, v, r, s = ((raw >> (2 + i * width)) & mask for i in (3, 2, 1, 0))
        b, f = (raw >> 1) & 1, raw & 1
        if f and not b:
            v, s = (v - u) & mask, (s + r) & mask
        outputs.append(
            (u << (3 * width + 2))
            | (v << (2 * width + 2))
            | (r << (width + 2))
            | (s << 2)
            | (b << 1)
            | f
        )
    before = tuple(
        tuple(
            (raw << work_width) >> (data_width + work_width - 1 - i) & 1
            for i in range(data_width + work_width)
        )
        for raw in range(count)
    )
    _, events = certified_and_channel_map(bound.circuit.instructions, before)
    check_flag_channel(
        bound.circuit.instructions,
        inverse.circuit.instructions,
        tuple(outputs),
        data_width,
        work_width,
        events,
        raw_branches=True,
    )
