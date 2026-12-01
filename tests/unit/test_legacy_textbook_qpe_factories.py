"""Original QPE constructors retain source powers and exact prepared-image erasure."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from itertools import product
from math import sqrt
from typing import Any

import pytest
import torch

from flagquantum.compiler.formats.legacy_component_resolution import (
    resolve_component_program,
)
from flagquantum.compiler.formats.legacy_textbook_qpe_factories import (
    textbook_qpe_library_factories,
)
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir.program import ProgramRecord, verify_program_record
from flagquantum.errors import SerializationError
from tests.unit.measurement_checks import forced_branch
from tests.unit.test_component_graph import _native_trace, _source_trace
from tests.unit.test_component_hierarchy_control import compare_layers
from tests.unit.test_legacy_arithmetic_factories import _library
from tests.unit.test_multi_control_component import atomic_leaves
from tests.unit.test_multiplexed_source_binding import logical_operator
from tests.unit.test_qubitization_phase_estimation import source_walk as source_walk
from tests.unit.test_register_component_calls import SourceCalls

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("width", (1, 2, 3))
def test_stored_walk_qpe_uses_exact_owned_powers(
    source_walk: Any, width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from qualtran.bloqs.phase_estimation import RectangularWindowState, TextbookQPE

    from flagquantum import Circuit
    from flagquantum.algorithms.primitives._block_binding import _BoundBlockOperation
    from flagquantum.compiler.formats.legacy_textbook_qpe_factories import ExactPair
    from flagquantum.compiler.formats.legacy_word_factories import _rename_program
    from flagquantum.compiler.registers.component_power import power_word_program
    from flagquantum.core.ir.program import FunctionRecord
    from tests.unit.test_qubitization_phase_estimation_component import (
        _dependencies,
        _snapshot_program,
    )

    preparation, (controlled, _, _), _, ports = _dependencies(source_walk, width)
    controlled = (
        _rename_program(controlled[0], "controlled_walk"),
        _rename_program(controlled[1], "controlled_walk"),
    )
    unitary = _snapshot_program(source_walk, ports).functions[0]
    powers = tuple(
        (
            (
                power_word_program(
                    controlled[0].functions[0],
                    2**index,
                    definitions=controlled[0].functions[1:],
                )
                if index
                else controlled[0]
            ),
            (
                power_word_program(
                    controlled[1].functions[0],
                    2**index,
                    definitions=controlled[1].functions[1:],
                )
                if index
                else controlled[1]
            ),
        )
        for index in range(width)
    )

    def prepare_owner(child: FunctionRecord) -> ExactPair:
        assert child == prepared.functions[0]
        return prepared, preparation[1]

    def power_owner(child: FunctionRecord, bits: int) -> tuple[ExactPair, ...]:
        assert child == unitary and bits == width
        return powers

    factories = textbook_qpe_library_factories(
        preparation_pair=prepare_owner, unitary_powers=power_owner
    )
    window = factories[
        "qualtran.bloqs.phase_estimation.qpe_window_state.RectangularWindowState"
    ]("prepare", None, {"bitsize": width})
    assert isinstance(window, ProgramRecord)
    prepared = window
    forward = factories["qualtran.bloqs.phase_estimation.text_book_qpe.TextbookQPE"](
        "main", None, {"unitary": unitary, "ctrl_state_prep": prepared.functions[0]}
    )
    assert isinstance(forward, ProgramRecord)
    inverse = factories["qualtran._infra.adjoint.Adjoint"](
        "main", None, {"subbloq": forward.functions[0]}
    )
    assert isinstance(inverse, ProgramRecord)
    source = TextbookQPE(source_walk, RectangularWindowState(width))
    for record, original in ((forward, source), (inverse, source.adjoint())):
        assert verify_program_record(record) == ()
        assert _native_trace(record) == _source_trace(
            SourceCalls, original.decompose_bloq()
        )
    expected = torch.as_tensor(source.tensor_contract(), dtype=torch.complex128)
    for name in ("qualtran", "cirq", "kickmix"):
        monkeypatch.setitem(sys.modules, name, None)
    logical = width + 2
    scratch = (logical, logical + 1)
    bound = bind_register_program(
        forward,
        ((width,), (width + 1,)),
        clean=(*range(width), *scratch),
        allow_workspace_outputs=True,
    )
    erased = bind_register_program(
        inverse,
        (tuple(range(width)), (width,), (width + 1,)),
        clean=scratch,
        input_ownership=tuple((i, False) for i in range(width)),
    )
    torch.testing.assert_close(
        logical_operator(bound.circuit, logical)[:, :4], expected, atol=2e-11, rtol=0
    )
    gates = (*bound.circuit.instructions, *erased.circuit.instructions)
    events = sum(g.name == "measure" for g in gates)
    from tests.unit.measurement_certificate import certify_erasure_histories

    assert (
        certify_erasure_histories(
            gates,
            n_wires=logical + 2,
            zero_wires=scratch,
        )
        == events
    )
    initial = torch.zeros(1 << (logical + 2), dtype=torch.complex128)
    initial[0] = 0.6
    initial[12] = torch.tensor(0.8j, dtype=torch.complex128)
    histories = product((0, 1), repeat=events) if events <= 8 else ((0,) * events,)
    for history in histories:
        actual = forced_branch(initial, gates, history) * sqrt(2**events)
        torch.testing.assert_close(actual, initial, atol=3e-11, rtol=0)
    circuit = Circuit(bound.circuit.n_wires)
    circuit.append(
        _BoundBlockOperation(bound.circuit.instructions, bound.circuit.n_wires)
    )
    assert circuit.to_ir().instructions == bound.circuit.instructions


@pytest.mark.parametrize("width", (1, 2, 3))
def test_owned_controlled_powers_preserve_stored_qpe(width: int) -> None:
    from qualtran.bloqs.basic_gates import ZPowGate
    from qualtran.bloqs.phase_estimation import RectangularWindowState, TextbookQPE

    from flagquantum.algorithms.primitives.phase_estimation_window import (
        rectangular_window_program,
    )
    from flagquantum.compiler.formats.legacy_textbook_qpe_factories import ExactPair
    from flagquantum.compiler.registers.phase.phase_estimation_component import (
        _z_powers,
    )
    from flagquantum.core.ir.program import FunctionRecord

    prep = rectangular_window_program(width)
    baseline = _resolve(TextbookQPE(ZPowGate(0.468), RectangularWindowState(width)))
    assert baseline.functions[0].registers is not None
    # Explicit providers replace the default ZPow provenance path. The owned
    # child has identical physics and intentionally different identity.
    unitary = FunctionRecord(
        "owned_unitary", (), registers=baseline.functions[0].registers[1:]
    )
    forward = _z_powers(width, 0.468)
    inverse = _z_powers(width, -0.468)

    def preparation(child: FunctionRecord) -> ExactPair:
        assert child == prepared.functions[0]
        from flagquantum.compiler.registers.bits.on_each import on_each_word_program
        from flagquantum.compiler.registers.component_adjoint import (
            adjoint_component_calls,
        )
        from flagquantum.compiler.registers.component_gate_function import (
            bit_gate_function,
        )
        from flagquantum.core.ir import CircuitIR, Instruction
        from flagquantum.core.ir.program.register_types import quantum_bit_type
        from flagquantum.core.ir.program.registers import Register

        gate = bit_gate_function(
            "h",
            (Register("q", quantum_bit_type()),),
            CircuitIR(1, (Instruction("h", (0,)),)),
        )
        each = on_each_word_program(width, gate)
        return prepared, adjoint_component_calls(prepared, ((each, each),))

    def powers(child: FunctionRecord, bits: int) -> tuple[ExactPair, ...]:
        assert child == unitary and bits == width
        return tuple(zip(forward, inverse, strict=True))

    factories = textbook_qpe_library_factories(
        preparation_pair=preparation, unitary_powers=powers
    )
    window = factories[
        "qualtran.bloqs.phase_estimation.qpe_window_state.RectangularWindowState"
    ]("prepare", None, {"bitsize": width})
    assert isinstance(window, ProgramRecord)
    prepared = window
    assert prep.functions[0].registers == prepared.functions[0].registers
    record = factories["qualtran.bloqs.phase_estimation.text_book_qpe.TextbookQPE"](
        "main", None, {"unitary": unitary, "ctrl_state_prep": prepared.functions[0]}
    )
    assert isinstance(record, ProgramRecord)
    erased = factories["qualtran._infra.adjoint.Adjoint"](
        "main", None, {"subbloq": record.functions[0]}
    )
    assert isinstance(erased, ProgramRecord)
    baseline_inverse = _resolve(
        TextbookQPE(ZPowGate(0.468), RectangularWindowState(width)).adjoint()
    )
    for actual, expected in ((record, baseline), (erased, baseline_inverse)):
        assert verify_program_record(actual) == ()
        assert _native_trace(actual) == _native_trace(expected)
        inputs = (tuple(range(width)), (width,)) if actual is erased else ((width,),)
        ownership = tuple((i, False) for i in range(width)) if actual is erased else ()
        clean = (width + 1,) if actual is erased else (*range(width), width + 1)
        assert bind_register_program(
            actual,
            inputs,
            clean=clean,
            allow_workspace_outputs=True,
            input_ownership=ownership,
        ) == bind_register_program(
            expected,
            inputs,
            clean=clean,
            allow_workspace_outputs=True,
            input_ownership=ownership,
        )


def _resolve(source: Any, depth: int = 0) -> ProgramRecord:
    return resolve_component_program(
        _library(source, depth), 0, textbook_qpe_library_factories()
    )


@pytest.mark.parametrize(
    "name",
    (
        "_textbook_qpe_small",
        "_textbook_qpe_using_m_bits",
        "_textbook_qpe_from_precision_and_delta",
        "_textbook_qpe_from_standard_deviation_eps",
    ),
)
@pytest.mark.parametrize("inverse", (False, True))
def test_all_original_qpe_constructor_examples(name: str, inverse: bool) -> None:
    from qualtran.bloqs.phase_estimation import text_book_qpe as module

    source = getattr(module, name).make()
    if inverse:
        source = source.adjoint()
    record = _resolve(source)
    assert not verify_program_record(record)
    deeper = _resolve(source, 1)
    assert not verify_program_record(deeper)
    assert deeper.functions[0].registers == record.functions[0].registers
    if record.functions[0].blocks:
        assert _native_trace(deeper) == _native_trace(record)
    else:
        assert not deeper.functions[0].blocks
    assert (
        record.functions[0].registers
        == _library(source).entries[0].declaration.registers
    )
    if name != "_textbook_qpe_small":
        assert not record.functions[0].blocks
        with pytest.raises(ValueError):
            bind_register_program(record, ())
    else:
        assert _native_trace(record) == _source_trace(
            SourceCalls, source.decompose_bloq()
        )


@pytest.mark.parametrize(
    "width,reverse,qft_inverse", tuple(product((1, 2, 3), (False, True), (False, True)))
)
def test_qpe_exact_source_calls_complex_isometry_and_inverse_cleanup(
    width: int, reverse: bool, qft_inverse: bool
) -> None:
    from qualtran.bloqs.basic_gates.rotation import ZPowGate
    from qualtran.bloqs.phase_estimation.qpe_window_state import RectangularWindowState
    from qualtran.bloqs.phase_estimation.text_book_qpe import TextbookQPE
    from qualtran.bloqs.qft.qft_text_book import QFTTextBook

    fourier = QFTTextBook(width, with_reverse=reverse)
    if qft_inverse:
        fourier = fourier.adjoint()
    source = TextbookQPE(ZPowGate(0.468), RectangularWindowState(width), fourier)
    record = _resolve(source)
    inverse = _resolve(source.adjoint())
    assert not verify_program_record(record)
    assert not verify_program_record(inverse)
    for obj, program in ((source, record), (source.adjoint(), inverse)):
        assert _native_trace(program) == _source_trace(
            SourceCalls, obj.decompose_bloq()
        )
        compare_layers(program, obj, atomic_leaves(program))
    bound = bind_register_program(
        record,
        ((width,),),
        clean=(*range(width), width + 1),
        allow_workspace_outputs=True,
    )
    expected = torch.tensor(source.tensor_contract(), dtype=torch.complex128)
    torch.testing.assert_close(
        logical_operator(bound.circuit, width + 1)[:, :2], expected, atol=8e-12, rtol=0
    )
    erased = bind_register_program(
        inverse,
        (tuple(range(width)), (width,)),
        clean=(width + 1,),
        input_ownership=tuple((i, False) for i in range(width)),
    )
    measurements = sum(
        i.name == "measure"
        for i in (*bound.circuit.instructions, *erased.circuit.instructions)
    )
    # Free is the prepared-image promise. Test that domain rather than treating
    # it as an arbitrary-input projection or discarding nonzero phase amplitude.
    initial = torch.zeros(1 << (width + 2), dtype=torch.complex128)
    initial[0] = 0.6
    initial[2] = torch.tensor(0.8j, dtype=torch.complex128)
    histories = (
        product((0, 1), repeat=measurements) if width <= 2 else ((0,) * measurements,)
    )
    for history in histories:
        result = forced_branch(
            initial,
            (*bound.circuit.instructions, *erased.circuit.instructions),
            history,
        ) * sqrt(2**measurements)
        torch.testing.assert_close(result, initial, atol=8e-12, rtol=0)


def test_qpe_rejects_unowned_same_signature_children() -> None:
    from qualtran.bloqs.basic_gates import XGate, ZPowGate
    from qualtran.bloqs.phase_estimation.qpe_window_state import RectangularWindowState
    from qualtran.bloqs.phase_estimation.text_book_qpe import TextbookQPE

    from flagquantum.compiler.formats.legacy_fixed_gate_factories import (
        fixed_gate_factories,
    )

    factories = {**textbook_qpe_library_factories(), **fixed_gate_factories()}
    with pytest.raises(SerializationError, match="context"):
        resolve_component_program(
            _library(TextbookQPE(XGate(), RectangularWindowState(2))), 0, factories
        )
    source = TextbookQPE(ZPowGate(0.468), RectangularWindowState(2))
    library = _library(source)
    factory = textbook_qpe_library_factories()[
        "qualtran.bloqs.phase_estimation.text_book_qpe.TextbookQPE"
    ]
    with pytest.raises(SerializationError):
        factory("bad", library.entries[0].declaration.registers, {})


def test_qpe_source_free_resolution_and_sdk_free_append(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from qualtran.bloqs.phase_estimation.text_book_qpe import _textbook_qpe_small

    from flagquantum import Circuit
    from flagquantum.algorithms.primitives._block_binding import _BoundBlockOperation

    source = _textbook_qpe_small.make()
    expected = torch.tensor(source.tensor_contract(), dtype=torch.complex128)
    library = _library(source)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "qualtran", None)
        patch.setitem(sys.modules, "cirq", None)
        patch.setitem(sys.modules, "flagquantum.algorithms", None)
        patch.setitem(sys.modules, "flagquantum.simulation", None)
        record = resolve_component_program(library, 0, textbook_qpe_library_factories())
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "qualtran", None)
        patch.setitem(sys.modules, "cirq", None)
        bound = bind_register_program(
            record, ((3,),), clean=(0, 1, 2, 4), allow_workspace_outputs=True
        )
        circuit = Circuit(bound.circuit.n_wires)
        circuit.append(
            _BoundBlockOperation(bound.circuit.instructions, bound.circuit.n_wires)
        )
        assert (
            circuit.to_ir().to_dict()["instructions"]
            == bound.circuit.to_dict()["instructions"]
        )
        actual = logical_operator(bound.circuit, 4)[:, :2]
    torch.testing.assert_close(actual, expected, atol=8e-12, rtol=0)


def test_exact_constructor_context_is_local_to_one_compilation() -> None:
    first = textbook_qpe_library_factories()
    second = textbook_qpe_library_factories()
    unitary = first["qualtran.bloqs.basic_gates.rotation.ZPowGate"](
        "u", None, {"exponent": 0.468}
    )
    window = first[
        "qualtran.bloqs.phase_estimation.qpe_window_state.RectangularWindowState"
    ]("window", None, {"bitsize": 2})
    assert isinstance(window, ProgramRecord)
    arguments = {"unitary": unitary, "ctrl_state_prep": window.functions[0]}
    assert not isinstance(unitary, ProgramRecord)
    # Same ports are insufficient: provenance belongs to this compilation.
    identifier = "qualtran.bloqs.phase_estimation.text_book_qpe.TextbookQPE"
    first[identifier]("qpe", None, arguments)
    with pytest.raises(SerializationError, match="context"):
        second[identifier]("qpe", None, arguments)


@pytest.mark.parametrize("width", (1, 2, 3))
def test_lp_preparation_owner_composes_full_stored_qpe(
    width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from tests._reference_dependencies import unavailable_reference

    try:
        import numpy as np
        from qualtran.bloqs.basic_gates import ZPowGate
        from qualtran.bloqs.phase_estimation import LPResourceState, TextbookQPE
    except ModuleNotFoundError as error:
        unavailable_reference(error)

    from flagquantum.algorithms.primitives.luis_perina_state import (
        luis_perina_state_program,
    )
    from flagquantum.ecosystem._phase_window_library import phase_window_factories
    from tests.unit.measurement_certificate import certify_erasure_histories

    source = TextbookQPE(ZPowGate(0.468), LPResourceState(width))
    expected_operator = torch.as_tensor(
        source.tensor_contract(), dtype=torch.complex128
    )
    library = _library(source, 0)
    factories = textbook_qpe_library_factories(
        preparation_factories=phase_window_factories()
    )
    program = resolve_component_program(library, 0, factories)
    assert verify_program_record(program) == ()
    expanded = resolve_component_program(_library(source, 1), 0, factories)
    assert verify_program_record(expanded) == ()
    assert _native_trace(program) == _source_trace(SourceCalls, source.decompose_bloq())
    scalar_effects = [
        function
        for function in program.functions
        if any(
            op.opcode == "scalar_phase"
            for block in function.blocks
            for op in block.operations
        )
    ]
    assert scalar_effects and all(f.registers == () for f in scalar_effects)
    for name in ("qualtran", "cirq", "kickmix"):
        monkeypatch.setitem(sys.modules, name, None)
    target = width + 1
    total = 2 * width + 6
    clean = (*range(1, width + 1), *range(width + 2, total))
    bound = bind_register_program(
        program, ((target,),), clean=clean, allow_workspace_outputs=True
    )
    assert bound == bind_register_program(
        expanded, ((target,),), clean=clean, allow_workspace_outputs=True
    )
    phase = bound.outputs[0]
    gates = bound.circuit.instructions
    measurements = sum(g.name == "measure" for g in gates)
    assert measurements == width + 2**width + width * (width - 1) // 2
    prepared = bind_register_program(
        luis_perina_state_program(width),
        (),
        clean=clean,
        allow_workspace_outputs=True,
    )
    assert gates[: len(prepared.circuit.instructions)] == prepared.circuit.instructions
    # The separately verified LP channel returns every private wire to zero.
    # Resume the all-history proof with that postcondition before QPE powers.
    remaining = gates[len(prepared.circuit.instructions) :]
    work = tuple(wire for wire in clean if wire not in phase)
    assert (
        certify_erasure_histories(remaining, n_wires=total, zero_wires=work)
        == measurements - width - 1
    )
    initial = torch.zeros(1 << total, dtype=torch.complex128)
    expected = torch.zeros_like(initial)
    coherent = torch.tensor([[1, 2j], [-3j, 4]], dtype=torch.complex128) / sqrt(30)
    for spectator, values in enumerate(coherent):
        for bit, amplitude in enumerate(values):
            initial[(spectator << (total - 1)) | (bit << (total - target - 1))] = (
                amplitude
            )
        output = (expected_operator @ values).reshape(1 << width, 2)
        for word, amplitudes in enumerate(output):
            phase_address = sum(
                int(bit) << (total - wire - 1)
                for bit, wire in zip(
                    np.binary_repr(word, width=width), phase, strict=True
                )
            )
            for bit, amplitude in enumerate(amplitudes):
                expected[
                    (spectator << (total - 1))
                    | phase_address
                    | (bit << (total - target - 1))
                ] = amplitude
    histories = (
        product((0, 1), repeat=measurements) if width <= 2 else ((0,) * measurements,)
    )
    for history in histories:
        actual = forced_branch(initial, gates, history) * sqrt(2**measurements)
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=0)
