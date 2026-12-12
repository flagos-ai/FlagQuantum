"""Retain the available controlled-CZ parent and prove its native leaf channel."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from collections import Counter
from itertools import product

import pytest
import torch

from flagquantum.compiler.registers.primitives.controlled_rotation_component import (
    positive_controlled_cz_power_program,
)
from flagquantum.core.ir.program import verify_program_record
from tests.unit.bit_view_call_checks import assert_source_bit_view_calls
from tests.unit.measurement_certificate import certify_erasure_histories
from tests.unit.measurement_checks import forced_branch
from tests.unit.test_mean_estimation_multiple_controls import bind

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("exponent", (0.0, -0.5, 0.25, -0.125, 1.0))
@pytest.mark.parametrize("control_count", (1, 2, 3))
def test_controlled_cz_parent_and_all_raw_measurement_branches(
    exponent: float, control_count: int
) -> None:
    try:
        import cirq
    except ModuleNotFoundError as error:
        from tests._reference_dependencies import unavailable_reference

        unavailable_reference(error)
    from qualtran import Controlled, CtrlSpec, DecomposeTypeError
    from qualtran.bloqs.basic_gates.rotation import CZPowGate
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    source = CZPowGate(exponent=exponent)
    for _ in range(control_count):
        source = Controlled(source, CtrlSpec())
    original = [b.bloq for b, _, _ in source.decompose_bloq().iter_bloqsoqs()]
    assert [type(b).__name__ for b in original] == [
        "Controlled",
        "CZPowGate" if control_count == 1 else "Controlled",
        "Controlled",
    ]
    assert [str(b) for b in original] == [
        "C[" * control_count + "And" + "]" * control_count,
        str(source.subbloq),
        "C[" * control_count + "And†" + "]" * control_count,
    ]
    for opaque in (original[0], original[2]):
        with pytest.raises(DecomposeTypeError, match="non-thru"):
            opaque.decompose_bloq()
    with pytest.raises(DecomposeTypeError):
        get_cost_value(source, QECGatesCost())
    graph = positive_controlled_cz_power_program(exponent, control_count=control_count)
    assert verify_program_record(graph) == ()
    assert len(graph.functions[0].blocks[0].operations) == 3
    assert_source_bit_view_calls(source.decompose_bloq(), graph)
    bound, logical, clean = bind(graph)
    assert logical == control_count + 2
    events = certify_erasure_histories(
        bound.circuit.instructions, n_wires=bound.circuit.n_wires, zero_wires=clean
    )
    # These are native primitives, not source prices for opaque controlled And.
    assert (
        events
        == Counter(g.name for g in bound.circuit.instructions)["measure"]
        == (control_count + 1) ** 2
    )
    counts = Counter(g.name for g in bound.circuit.instructions)
    assert counts["t"] + counts["tdg"] == 4 * (control_count + 1) ** 2
    reference = torch.tensor(
        cirq.unitary(
            cirq.CZPowGate(exponent=exponent).controlled(num_controls=control_count)
        ),
        dtype=torch.complex128,
    )
    stride = 1 << len(clean)
    size = 1 << logical
    inputs = [torch.eye(size, dtype=torch.complex128)[:, i] for i in range(size)]
    superposition = torch.tensor(
        [complex(i + 1, 2 * i - 5) for i in range(size)], dtype=torch.complex128
    )
    inputs.append(superposition / superposition.norm())
    for column in inputs:
        initial = torch.zeros(1 << bound.circuit.n_wires, dtype=torch.complex128)
        initial[::stride] = column
        expected = torch.zeros_like(initial)
        expected[::stride] = reference @ column
        histories = (
            product((0, 1), repeat=events)
            if control_count == 1
            else (
                (0,) * events,
                (1,) * events,
                tuple(i % 2 for i in range(events)),
                tuple(1 - i % 2 for i in range(events)),
            )
        )
        for history in histories:
            torch.testing.assert_close(
                forced_branch(initial, bound.circuit.instructions, history)
                * 2 ** (events / 2),
                expected,
                atol=1e-11,
                rtol=0,
            )
