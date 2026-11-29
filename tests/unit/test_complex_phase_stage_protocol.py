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
