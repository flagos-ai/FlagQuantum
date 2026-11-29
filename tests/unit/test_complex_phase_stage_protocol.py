"""Named Bloq phase children retain available source decompositions recursively."""

import pytest

from flagquantum.compiler.registers.component_definition_match import (
    matches_component_definition,
)
from flagquantum.compiler.registers.primitives.controlled_rotation_component import (
    controlled_z_power_program,
)
from flagquantum.ecosystem.cirq._complex_phase_stages import typed_signed_phase
from tests.unit.bit_view_call_checks import assert_source_bit_view_calls

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("index", (0, 1, 2, 7, 31))
@pytest.mark.parametrize("sign", (0, 1))
@pytest.mark.parametrize("inverse", (False, True))
@pytest.mark.parametrize("control_count", (0, 1, 2))
def test_named_signed_stage_root_and_named_z_power_dependency(
    index: int, sign: int, inverse: bool, control_count: int
) -> None:
    from qualtran import Controlled, CtrlSpec
    from qualtran.bloqs.basic_gates import SGate, TGate
    from qualtran.bloqs.basic_gates.rotation import CZPowGate, ZPowGate
    from qualtran.bloqs.mcmt.controlled_via_and import ControlledViaAnd

    power = (-1 if inverse else 1) / 2 ** (index + 1)
    if sign:
        source = CZPowGate(exponent=-power)
        for _ in range(control_count):
            source = Controlled(source, CtrlSpec())
    else:
        bare = (
            SGate(is_adjoint=inverse)
            if index == 0
            else TGate(is_adjoint=inverse) if index == 1 else ZPowGate(exponent=power)
        )
        source = ControlledViaAnd(bare, CtrlSpec(cvs=0))
        for _ in range(control_count):
            source = source.get_ctrl_system(CtrlSpec())[0]
    record = typed_signed_phase(index, sign, inverse, control_count)
    assert_source_bit_view_calls(
        source.decompose_bloq(), record, record.functions[0].name
    )
    if not sign and index >= 2:
        source_children = [
            b.bloq for b, _, _ in source.decompose_bloq().iter_bloqsoqs()
        ]
        assert isinstance(source_children[1], CZPowGate)
        assert source_children[1].exponent == power
        child = record.functions[0].blocks[0].operations[1].callee
        assert child is not None
        assert matches_component_definition(
            record, child, controlled_z_power_program(power)
        )


@pytest.mark.parametrize("width", (1, 2, 3))
def test_zero_precision_source_model_counts_no_phase_calls_or_phase_work(
    width: int,
) -> None:
    import sys

    from qualtran.bloqs.mean_estimation.complex_phase_oracle import (
        ComplexPhaseOracle as Source,
    )
    from qualtran.bloqs.mean_estimation.complex_phase_oracle_test import ExampleSelect
    from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value

    from flagquantum.algorithms.primitives.complex_phase_oracle import (
        ComplexPhaseOracle,
    )
    from flagquantum.compiler.registers.resources.symbolic_resource_model import (
        SymbolicResourceFormula,
    )
    from flagquantum.core.ir.program.register_types import opaque_register_type
    from flagquantum.core.ir.program.registers import Register

    source = Source(ExampleSelect(width), 0)
    expected = get_cost_value(source, QECGatesCost())
    peak = get_cost_value(source, QubitCount())
    encoder = SymbolicResourceFormula(
        and_bloq=0, clifford=width, measurement=0, logical_qubits=2 * width
    )
    with pytest.MonkeyPatch.context() as blocked:
        for sdk in ("qualtran", "cirq", "kickmix"):
            blocked.setitem(sys.modules, sdk, None)
        actual = ComplexPhaseOracle(
            (),
            (Register("selection", opaque_register_type(width)),),
            (Register("target", opaque_register_type(width)),),
            0,
        ).source_resource_model(encoder, encoder)
    for field in (
        "t",
        "toffoli",
        "cswap",
        "and_bloq",
        "clifford",
        "rotation",
        "measurement",
    ):
        assert getattr(actual, field) == getattr(expected, field)
    assert actual.logical_qubits == peak == 2 * width + 1
