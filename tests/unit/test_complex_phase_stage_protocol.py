"""Named Bloq phase children retain available source decompositions recursively."""

from tests._reference_dependencies import unavailable_reference

try:
    import numpy as np
except ModuleNotFoundError as _reference_import_error:
    unavailable_reference(_reference_import_error)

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


@pytest.mark.parametrize("count", (2, 3, 4))
@pytest.mark.parametrize("kind", ("negative", "array", "word", "heterogeneous"))
def test_pauli_controls_merge_existing_toffoli_clause_in_source_order(
    count: int, kind: str
) -> None:
    from qualtran import CtrlSpec, QBit, QUInt
    from qualtran.bloqs.basic_gates import Toffoli

    from flagquantum.compiler.formats.legacy_component_arguments import (
        ControlSpecification,
    )
    from flagquantum.compiler.formats.legacy_word_factories import _rename_program
    from flagquantum.core.ir.program.register_types import quantum_bit_type
    from flagquantum.core.ir.program.registers import RegisterType
    from flagquantum.ecosystem.cirq._complex_phase_ownership import _x_owner
    from tests.unit.measurement_certificate import certify_erasure_histories
    from tests.unit.sparse_register_execution import execute_sparse_register
    from tests.unit.test_mean_estimation_multiple_controls import bind

    values = {
        "negative": (np.array(0),),
        "array": (np.array([0, 1]),),
        "word": (np.array(2),),
        "heterogeneous": (np.array(2), np.array(0)),
    }[kind]
    source_types = (
        (QUInt(2), QBit())
        if kind == "heterogeneous"
        else (QUInt(2),) if kind == "word" else (QBit(),)
    )
    native_types = (
        (RegisterType("uint", 2), quantum_bit_type())
        if kind == "heterogeneous"
        else (RegisterType("uint", 2),) if kind == "word" else (quantum_bit_type(),)
    )
    spec = CtrlSpec(qdtypes=source_types, cvs=values)
    source = Toffoli()
    for _ in range(count - 2):
        source = source.get_ctrl_system(CtrlSpec())[0]
    source = source.get_ctrl_system(spec)[0]
    owner = _x_owner(count)
    assert owner.select is not None
    selected = owner.select(
        ControlSpecification(tuple(zip(native_types, values, strict=True)))
    )
    record = _rename_program(selected.pair[0], "main")
    assert_source_bit_view_calls(
        source.decompose_bloq(), record, record.functions[0].name
    )
    bound, logical, clean = bind(record)
    ir = bound.circuit
    events = sum(op.name == "measure" for op in ir.instructions)
    from qualtran.resource_counting import QECGatesCost, QubitCount, get_cost_value

    assert (
        events
        == count
        + sum(
            int(dtype.num_bits) * value.size
            for dtype, value in zip(source_types, values, strict=True)
        )
        - 1
    )
    assert sum(op.name in {"t", "tdg"} for op in ir.instructions) == 4 * events
    model = get_cost_value(source, QECGatesCost())
    assert model.and_bloq == model.measurement == events
    assert get_cost_value(source, QubitCount()) == ir.n_wires
    assert (
        certify_erasure_histories(
            ir.instructions,
            n_wires=ir.n_wires,
            zero_wires=clean,
            check_clean_output=False,
        )
        == events
    )
    expected = source.tensor_contract()
    stride = 1 << len(clean)
    for column in range(1 << logical):
        actual = execute_sparse_register(ir, {column * stride: 1 + 0j}, seed=19)
        target = {
            row * stride: complex(expected[row, column])
            for row in range(1 << logical)
            if abs(expected[row, column]) > 1e-12
        }
        assert all(
            actual.get(key, 0) == pytest.approx(target.get(key, 0), abs=1e-11)
            for key in actual.keys() | target.keys()
        )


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
