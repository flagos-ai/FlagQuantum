"""Typed walk-QPE stages retain source powers, zero controls and clean storage."""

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

from flagquantum.algorithms.primitives.phase_estimation_window import (
    rectangular_window_program,
)
from flagquantum.compiler.formats.legacy_qubitization_qpe_factories import (
    ExactPair,
    WalkDependencies,
    qubitization_qpe_factories,
)
from flagquantum.compiler.formats.legacy_word_factories import _rename_program
from flagquantum.compiler.registers.bits.on_each import on_each_word_program
from flagquantum.compiler.registers.component_adjoint import adjoint_component_calls
from flagquantum.compiler.registers.component_gate_function import bit_gate_function
from flagquantum.compiler.registers.component_power import (
    binary_power_program,
    power_word_program,
)
from flagquantum.compiler.registers.component_wire_graph import qubit_component_program
from flagquantum.compiler.registers.phase.qubitization_phase_estimation_component import (
    qubitization_phase_estimation_program,
)
from flagquantum.compiler.registers.phase.textbook_qft_component import (
    textbook_qft_program,
)
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.core.ir.program import ProgramRecord, verify_program_record
from flagquantum.core.ir.program.register_types import (
    bounded_unsigned_register_type,
    opaque_register_type,
    quantum_bit_type,
)
from flagquantum.core.ir.program.registers import Register
from flagquantum.core.ir.program.signatures import Signature
from flagquantum.ecosystem.cirq._register_emitter import import_register_emitter
from tests.unit.measurement_checks import forced_branch
from tests.unit.test_component_graph import _native_trace, _source_trace
from tests.unit.test_multiplexed_source_binding import logical_operator
from tests.unit.test_qubitization_phase_estimation import source_walk as source_walk
from tests.unit.test_register_component_calls import SourceCalls


@pytest.mark.parametrize("retain_signal_junk", (False, True))
def test_original_small_hubbard_lp14_forward_dependency_closure(
    retain_signal_junk: bool,
) -> None:
    """Keep the actual fourteen-bit root and every finite power dependency."""
    from qualtran.bloqs.phase_estimation.qubitization_qpe import (
        _qubitization_qpe_hubbard_model_small,
    )

    from flagquantum.algorithms.primitives.luis_perina_state import (
        luis_perina_state_inverse_program,
        luis_perina_state_program,
    )
    from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
    from flagquantum.ecosystem._hubbard_walk_component_library import (
        capture_hubbard_walk_context,
    )
    from tests.unit.test_sparse_chemistry_prepare_component import bind_used_workspace

    source = _qubitization_qpe_hubbard_model_small.make()
    assert source.m_bits == 14
    context = capture_hubbard_walk_context(
        source.walk, retain_signal_junk=retain_signal_junk
    )
    ordinary_pair = context.pair()
    controlled_pair = context.pair(controlled=True)
    ordinary = ordinary_pair[0]
    controlled = controlled_pair[0]
    assert context.positive_reflection_pair is not None
    positive = context.positive_reflection_pair[0]
    reflection_ports = positive.functions[0].registers
    assert reflection_ports is not None
    flip = bit_gate_function(
        "open_control_x",
        (Register("q", quantum_bit_type()),),
        CircuitIR(1, (Instruction("x", (0,)),)),
    )
    builder = ComponentProgramBuilder(Signature(reflection_ports), (flip,))
    state = dict(builder.inputs)
    state["control"] = builder.call_dict(flip.name, {"q": state["control"]})["q"]
    state = builder.call_program(positive, state)
    state["control"] = builder.call_dict(flip.name, {"q": state["control"]})["q"]
    reflection = builder.finalize(state)
    powers = tuple(binary_power_program(ordinary, i) for i in range(1, 14))
    forward = qubitization_phase_estimation_program(
        luis_perina_state_program(14),
        controlled,
        reflection,
        powers,
        textbook_qft_program(14, adjoint=True),
        tuple(context.signature),
    )
    assert not verify_program_record(forward)
    inverse = qubitization_phase_estimation_program(
        luis_perina_state_program(14),
        controlled,
        reflection,
        powers,
        textbook_qft_program(14, adjoint=True),
        tuple(context.signature),
        adjoint=True,
        inverse_pairs=(
            (luis_perina_state_program(14), luis_perina_state_inverse_program(14)),
            controlled_pair,
            (reflection, reflection),
            *tuple(
                (power, binary_power_program(ordinary_pair[1], i))
                for i, power in enumerate(powers, 1)
            ),
            (textbook_qft_program(14, adjoint=True), textbook_qft_program(14)),
        ),
    )
    assert not verify_program_record(inverse)
    assert (
        Signature(inverse.functions[0].registers or ())
        == Signature(forward.functions[0].registers or ()).adjoint()
    )
    assert all(function.blocks for function in forward.functions)
    if not retain_signal_junk:
        assert _native_trace(forward) == _source_trace(
            SourceCalls, source.decompose_bloq()
        )
    else:
        assert tuple(context.signature)[-1].name == "signal_temp"
        # The retained port is threaded through every walk power. It remains
        # caller-owned in both root directions and is never private work.
        assert forward.functions[0].registers is not None
        assert inverse.functions[0].registers is not None
        assert forward.functions[0].registers[-1] == tuple(context.signature)[-1]
        assert inverse.functions[0].registers[-1] == tuple(context.signature)[-1]
    # Physical child inventory is separate from the original QEC resource model.
    # Whole-QPE physical and complex-channel acceptance remains a separate duty.
    bound, target_width = bind_used_workspace(
        _rename_program(ordinary, "main"), allow_workspace_outputs=True
    )
    assert target_width == (18 if retain_signal_junk else 16)
    assert len(bound.circuit.instructions) == 963
    assert (2**14 - 2) * len(bound.circuit.instructions) == 15_775_866


def test_original_ising_factory_binds_complete_retained_native_dependencies() -> None:
    """Bind the actual four-bit factory without reference snapshot children."""
    from collections import Counter

    from qualtran.bloqs.phase_estimation.qubitization_qpe import (
        _qubitization_qpe_ising,
    )

    from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
    from flagquantum.ecosystem._pauli_walk_component_library import (
        capture_pauli_walk_context,
    )
    from tests.unit.measurement_certificate import certify_erasure_histories
    from tests.unit.test_sparse_chemistry_prepare_component import bind_used_workspace

    source = _qubitization_qpe_ising.make()
    assert source.m_bits == 4
    context = capture_pauli_walk_context(source.walk)
    ordinary = tuple(_rename_program(record, "ising_walk") for record in context.pair())
    controlled = context.pair(controlled=True)
    assert context.positive_reflection_pair is not None
    positive = context.positive_reflection_pair[0]
    reflection_ports = positive.functions[0].registers
    assert reflection_ports is not None
    x = bit_gate_function(
        "open_control_x",
        (Register("q", quantum_bit_type()),),
        CircuitIR(1, (Instruction("x", (0,)),)),
    )
    builder = ComponentProgramBuilder(Signature(reflection_ports), (x,))
    state = dict(builder.inputs)
    state["control"] = builder.call_dict(x.name, {"q": state["control"]})["q"]
    state = builder.call_program(positive, state)
    state["control"] = builder.call_dict(x.name, {"q": state["control"]})["q"]
    reflection = builder.finalize(state)
    preparation = rectangular_window_program(4)
    h = bit_gate_function(
        "h",
        (Register("q", quantum_bit_type()),),
        CircuitIR(1, (Instruction("h", (0,)),)),
    )
    each = on_each_word_program(4, h)
    preparation_pair = preparation, adjoint_component_calls(
        preparation, ((each, each),)
    )
    powers = tuple(
        tuple(
            power_word_program(
                record.functions[0], exponent, definitions=record.functions[1:]
            )
            for record in ordinary
        )
        for exponent in (2, 4, 8)
    )
    forward, inverse = _programs_from_pairs(
        preparation_pair,
        (controlled, (reflection, reflection), tuple((p[0], p[1]) for p in powers)),
        (textbook_qft_program(4, adjoint=True), textbook_qft_program(4)),
        tuple(context.signature),
    )
    for record in (forward, inverse):
        assert not verify_program_record(record)
        assert all(function.blocks for function in record.functions)
    bound, target_width = bind_used_workspace(forward, allow_workspace_outputs=True)
    backward, inverse_width = bind_used_workspace(inverse, allow_workspace_outputs=True)
    assert inverse_width == target_width + 4
    assert sum(map(len, bound.outputs)) == target_width + 4
    assert sum(map(len, backward.outputs)) == target_width
    assert not any(gate.name == "any" for gate in bound.circuit.instructions)
    expected = Counter({"h": 4})
    for child, repetitions in (
        (controlled[0], 1),
        (ordinary[0], 14),
        (reflection, 6),
        (textbook_qft_program(4, adjoint=True), 1),
    ):
        child_bound, _ = bind_used_workspace(_rename_program(child, "main"))
        expected.update(
            {
                name: count * repetitions
                for name, count in Counter(
                    gate.name for gate in child_bound.circuit.instructions
                ).items()
            }
        )
    assert Counter(gate.name for gate in bound.circuit.instructions) == expected
    events = certify_erasure_histories(
        bound.circuit.instructions,
        n_wires=bound.circuit.n_wires,
        zero_wires=tuple(range(target_width, bound.circuit.n_wires)),
        check_clean_output=False,
    )
    assert events == expected["measure"]
    inverse_events = certify_erasure_histories(
        backward.circuit.instructions,
        n_wires=backward.circuit.n_wires,
        zero_wires=tuple(range(inverse_width, backward.circuit.n_wires)),
        check_clean_output=False,
    )
    assert inverse_events == events
    from tests.unit.test_sparse_chemistry_prepare import _branch

    def branch_gates(ir: CircuitIR) -> tuple[Instruction, ...]:
        # The existing sparse evaluator accepts CX but has no SWAP atom.
        return tuple(
            emitted
            for gate in ir.instructions
            for emitted in (
                (
                    Instruction("cx", gate.wires),
                    Instruction("cx", tuple(reversed(gate.wires))),
                    Instruction("cx", gate.wires),
                )
                if gate.name == "swap"
                else (gate,)
            )
        )

    initial = {0: 1 / sqrt(6), 1: 1j / sqrt(3), 3: -1 / sqrt(2)}
    work = bound.circuit.n_wires - target_width
    evolved = _branch(
        branch_gates(bound.circuit),
        bound.circuit.n_wires,
        (0,) * events,
        {key << work: value for key, value in initial.items()},
        normalize_measurements=True,
    )
    output_wires = tuple(wire for word in bound.outputs for wire in word)
    output_masks = tuple(
        1 << (bound.circuit.n_wires - 1 - wire) for wire in output_wires
    )
    output_mask = sum(output_masks)
    assert all(key & ~output_mask == 0 for key in evolved)
    inverse_work = backward.circuit.n_wires - inverse_width
    decoded = {
        sum(
            int(bool(key & mask)) << (inverse_width - 1 - i)
            for i, mask in enumerate(output_masks)
        ): value
        for key, value in evolved.items()
    }
    expected_forward = _retained_source_walk_channel(source, context.signature, initial)
    for key in decoded.keys() | expected_forward.keys():
        assert decoded.get(key, 0) == pytest.approx(
            expected_forward.get(key, 0), abs=2e-9
        )
    restored = _branch(
        branch_gates(backward.circuit),
        backward.circuit.n_wires,
        (1,) * inverse_events,
        {key << inverse_work: value for key, value in decoded.items()},
        normalize_measurements=True,
    )
    restored_wires = tuple(wire for word in backward.outputs for wire in word)
    expected_state = {
        sum(
            ((key >> (target_width - 1 - i)) & 1)
            << (backward.circuit.n_wires - 1 - wire)
            for i, wire in enumerate(restored_wires)
        ): value
        for key, value in initial.items()
    }
    for key in restored.keys() | expected_state.keys():
        assert restored.get(key, 0) == pytest.approx(
            expected_state.get(key, 0), abs=2e-9
        )
    import sys
    from unittest.mock import patch

    from examples.algorithms.binary_field_arithmetic import FieldOperation
    from flagquantum import Circuit

    with patch.dict(sys.modules, {"qualtran": None, "cirq": None, "kickmix": None}):
        circuit = Circuit(bound.circuit.n_wires).append(
            FieldOperation(bound.circuit.n_wires, bound.circuit.instructions)
        )
        assert circuit.to_ir().instructions == bound.circuit.instructions


pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def _retained_source_walk_channel(
    source: Any,
    targets: Signature,
    initial: dict[int, complex],
    measurement_outcome: int = 1,
) -> dict[int, complex]:
    """Execute unchanged source recipes with explicitly shared signal storage."""
    pytest.importorskip("cirq")
    import cirq
    from qualtran._infra.gate_with_registers import get_named_qubits
    from qualtran.bloqs.reflections.reflection_using_prepare import (
        ReflectionUsingPrepare,
    )

    from tests.unit.test_hubbard_hamiltonian_gqsp import (
        _modadd_leaf,
        _source_sparse_branch,
    )

    named = get_named_qubits(source.signature)
    signal = {
        reg.name: tuple(
            cirq.NamedQubit(f"retained_{reg.name}_{i}")
            for i in range(int(reg.total_bits()))
        )
        for reg in targets
        if reg.name.startswith("signal_")
    }
    visible = (
        *(tuple(named["qpe_reg"].flat) if "qpe_reg" in named else ()),
        *(
            q
            for reg in targets
            for q in (
                signal[reg.name] if reg.name in signal else tuple(named[reg.name].flat)
            )
        ),
    )

    def terminal(op: Any) -> bool:
        return (
            isinstance(op.gate, ReflectionUsingPrepare)
            or _modadd_leaf(op) is not None
            or cirq.is_measurement(op)
            or isinstance(op, cirq.ClassicallyControlledOperation)
            or isinstance(op.gate, cirq.ResetChannel)
            or (len(op.qubits) <= 3 and cirq.has_unitary(op))
        )

    operations = []
    for op in cirq.decompose(source.on_registers(**named), keep=terminal):
        if not isinstance(op.gate, ReflectionUsingPrepare):
            operations.append(op)
            continue

        class RecordingManager(cirq.SimpleQubitManager):
            def __init__(self) -> None:
                super().__init__(prefix="source_reflection")
                self.groups: list[list[Any]] = []

            def qalloc(self, n: int, dim: int = 2) -> list[Any]:
                result = super().qalloc(n, dim)
                self.groups.append(result)
                return result

        manager = RecordingManager()
        body = cirq.decompose_once(op, context=cirq.DecompositionContext(manager))
        groups = manager.groups[int(op.gate.control_val is None) :]
        registers = tuple(op.gate.prepare_gate.junk_registers)
        mapping = {
            old: new
            for reg, group in zip(registers, groups, strict=True)
            for old, new in zip(group, signal["signal_" + reg.name], strict=True)
        }
        operations.extend(
            child.transform_qubits({q: mapping.get(q, q) for q in child.qubits})
            for child in cirq.flatten_to_ops(body)
        )
    primitive = list(
        cirq.decompose(
            operations,
            keep=lambda op: terminal(op)
            and not isinstance(op.gate, ReflectionUsingPrepare),
        )
    )
    return _source_sparse_branch(primitive, visible, initial, measurement_outcome)


def _snapshot_program(
    source: Any, ports: tuple[Register, ...], inverse: bool = False
) -> ProgramRecord:
    """Wrap the already accepted finite SDK snapshot, with its private work.

    This is a test replacement child, not a constructor implementation or a
    claim that the source's registerless scalar graph is natively admitted.
    """
    emitter = import_register_emitter(source)
    circuit = emitter.snapshots[int(inverse)]
    bit = quantum_bit_type()
    leaf = ProgramRecord(
        (
            bit_gate_function(
                "snapshot",
                tuple(Register(f"q{i}", bit) for i in range(circuit.n_wires)),
                circuit,
            ),
        )
    )
    wires = {}
    cursor = 0
    for reg in ports:
        width = int(reg.total_bits())
        wires[reg.name] = tuple(range(cursor, cursor + width))
        cursor += width
    return qubit_component_program(
        Signature(ports),
        wires,
        wires,
        ((leaf, {f"q{i}": (i,) for i in range(circuit.n_wires)}),),
    )


def _dependencies(
    walk: Any, width: int
) -> tuple[ExactPair, WalkDependencies, ExactPair, tuple[Register, ...]]:
    from qualtran import CtrlSpec

    selection = Register("selection", bounded_unsigned_register_type(1, 2))
    target = Register("target", opaque_register_type(1))
    bit = quantum_bit_type()
    ports = (selection, target)
    ordinary = tuple(
        _rename_program(_snapshot_program(walk, ports, inverse), "walk")
        for inverse in (False, True)
    )
    control_ports = (Register("ctrl", bit), *ports)
    controlled = tuple(
        _snapshot_program(walk.controlled(), control_ports, inverse)
        for inverse in (False, True)
    )
    reflect_ports = (Register("control", bit), selection)
    reflection = tuple(
        _snapshot_program(
            walk.reflect.controlled(CtrlSpec(cvs=0)), reflect_ports, inverse
        )
        for inverse in (False, True)
    )
    powers = tuple(
        power_word_program(
            ordinary[0].functions[0], 2**i, definitions=ordinary[0].functions[1:]
        )
        for i in range(1, width)
    )
    reverse_powers = tuple(
        power_word_program(
            ordinary[1].functions[0], 2**i, definitions=ordinary[1].functions[1:]
        )
        for i in range(1, width)
    )
    prep = rectangular_window_program(width)
    h = bit_gate_function(
        "hadamard", (Register("q", bit),), CircuitIR(1, (Instruction("h", (0,)),))
    )
    each = on_each_word_program(width, h)
    unprep = adjoint_component_calls(prep, ((each, each),))
    qft = textbook_qft_program(width, adjoint=True)
    return (
        (prep, unprep),
        (
            (controlled[0], controlled[1]),
            (reflection[0], reflection[1]),
            tuple(zip(powers, reverse_powers, strict=True)),
        ),
        (qft, textbook_qft_program(width)),
        ports,
    )


def _programs(walk: Any, width: int) -> tuple[ProgramRecord, ProgramRecord]:
    prep, (control, reflection, powers), qft, ports = _dependencies(walk, width)
    return _programs_from_pairs(prep, (control, reflection, powers), qft, ports)


@pytest.mark.parametrize("width", (1, 2, 3))
def test_source_root_calls_complete_complex_isometry_and_all_small_histories(
    source_walk: Any, width: int
) -> None:
    from qualtran.bloqs.phase_estimation import QubitizationQPE, RectangularWindowState

    source = QubitizationQPE(source_walk, RectangularWindowState(width))
    forward, inverse = _programs(source_walk, width)
    for record, original in ((forward, source), (inverse, source.adjoint())):
        assert not verify_program_record(record)
        assert _native_trace(record) == _source_trace(
            SourceCalls, original.decompose_bloq()
        )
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
    expected = torch.as_tensor(source.tensor_contract(), dtype=torch.complex128)
    torch.testing.assert_close(
        logical_operator(bound.circuit, logical)[:, :4], expected, atol=4e-11, rtol=0
    )
    initial = torch.zeros(1 << bound.circuit.n_wires, dtype=torch.complex128)
    seed = torch.tensor((0.5, 0.5j, -0.5, -0.5j), dtype=torch.complex128)
    initial[:16:4] = seed
    gates = (*bound.circuit.instructions, *erased.circuit.instructions)
    measurements = sum(g.name == "measure" for g in gates)
    histories = (
        product((0, 1), repeat=measurements) if width <= 2 else ((0,) * measurements,)
    )
    for history in histories:
        restored = forced_branch(initial, gates, history) * sqrt(2**measurements)
        torch.testing.assert_close(restored, initial, atol=4e-11, rtol=0)


def test_walk_qpe_refuses_missing_powers_and_control_context(source_walk: Any) -> None:
    forward, _ = _programs(source_walk, 2)
    assert forward.functions[0].registers is not None
    prep = rectangular_window_program(2)
    qft = textbook_qft_program(2, adjoint=True)
    bit = quantum_bit_type()
    wrong = ProgramRecord(
        (
            bit_gate_function(
                "wrong", (Register("q", bit),), CircuitIR(1, (Instruction("x", (0,)),))
            ),
        )
    )
    with pytest.raises(ValueError, match="explicit powers"):
        qubitization_phase_estimation_program(
            prep, wrong, wrong, (), qft, (Register("target", bit),)
        )
    with pytest.raises(ValueError, match="control port"):
        qubitization_phase_estimation_program(
            prep, wrong, wrong, (wrong,), qft, (Register("target", bit),)
        )


@pytest.mark.parametrize("default_qft", (False, True))
def test_constructor_uses_exact_owned_context_and_inverse(
    source_walk: Any, default_qft: bool
) -> None:
    import sys

    from flagquantum.core.ir.program import FunctionRecord

    preparation, walk, fourier, ports = _dependencies(source_walk, 2)
    prep_child = FunctionRecord(
        "prepare", (), registers=preparation[0].functions[0].registers
    )
    walk_child = FunctionRecord("walk", (), registers=ports)
    qft_child = FunctionRecord(
        "fourier", (), registers=fourier[0].functions[0].registers
    )

    def prep_owner(child: FunctionRecord) -> ExactPair:
        assert child == prep_child
        return preparation

    def walk_owner(child: FunctionRecord, width: int) -> WalkDependencies:
        assert child == walk_child and width == 2
        return walk

    def qft_owner(child: FunctionRecord) -> ExactPair:
        assert not default_qft and child == qft_child
        return fourier

    factories = qubitization_qpe_factories(
        preparation_pair=prep_owner,
        walk_dependencies=walk_owner,
        fourier_pair=qft_owner,
    )
    forward_factory = factories[
        "qualtran.bloqs.phase_estimation.qubitization_qpe.QubitizationQPE"
    ]
    arguments = {"walk": walk_child, "ctrl_state_prep": prep_child}
    if not default_qft:
        arguments["qft_inv"] = qft_child
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "qualtran", None)
        patch.setitem(sys.modules, "cirq", None)
        forward = forward_factory("main", None, arguments)
        inverse = factories["qualtran._infra.adjoint.Adjoint"](
            "main",
            None,
            {
                "subbloq": (
                    forward.functions[0]
                    if isinstance(forward, ProgramRecord)
                    else forward
                )
            },
        )
        assert isinstance(forward, ProgramRecord) and isinstance(inverse, ProgramRecord)
        accepted = _programs_from_pairs(preparation, walk, fourier, ports)
        for actual, expected in zip((forward, inverse), accepted, strict=True):
            inverse_direction = actual is inverse
            inputs = ((0, 1), (2,), (3,)) if inverse_direction else ((2,), (3,))
            # Parameterize bindings explicitly so ownership remains a typed
            # input contract, rather than a mutable numerical test side effect.
            if inverse_direction:
                a = bind_register_program(
                    actual,
                    inputs,
                    clean=(4, 5),
                    input_ownership=((0, False), (1, False)),
                )
                b = bind_register_program(
                    expected,
                    inputs,
                    clean=(4, 5),
                    input_ownership=((0, False), (1, False)),
                )
            else:
                a = bind_register_program(
                    actual, inputs, clean=(0, 1, 4, 5), allow_workspace_outputs=True
                )
                b = bind_register_program(
                    expected, inputs, clean=(0, 1, 4, 5), allow_workspace_outputs=True
                )
            assert a.circuit.to_json() == b.circuit.to_json()
    from flagquantum.errors import SerializationError

    with pytest.raises(SerializationError):
        forward_factory("bad", None, {})


def _programs_from_pairs(
    preparation: ExactPair,
    walk: WalkDependencies,
    fourier: ExactPair,
    ports: tuple[Register, ...],
) -> tuple[ProgramRecord, ProgramRecord]:
    control, reflection, powers = walk
    result = []
    for inverse in (False, True):
        result.append(
            qubitization_phase_estimation_program(
                preparation[0],
                control[0],
                reflection[0],
                tuple(p[0] for p in powers),
                fourier[0],
                ports,
                adjoint=inverse,
                inverse_pairs=(preparation, control, reflection, *powers, fourier),
            )
        )
    return result[0], result[1]


def test_native_library_resolution_retains_owned_helper_closures(
    source_walk: Any,
) -> None:
    """Exercise the resolver naming boundary without claiming source wire success."""
    import sys
    from collections.abc import Mapping

    from flagquantum import Circuit
    from flagquantum.algorithms.primitives._block_binding import _BoundBlockOperation
    from flagquantum.compiler.formats.legacy_component_arguments import (
        ComponentArgument,
        ComponentReference,
    )
    from flagquantum.compiler.formats.legacy_component_library import (
        ComponentDeclaration,
        ComponentLibrary,
        ComponentLibraryEntry,
    )
    from flagquantum.compiler.formats.legacy_component_resolution import (
        ComponentFactory,
        ResolvedArgument,
        resolve_component_program,
    )
    from flagquantum.core.ir.program import FunctionRecord

    preparation, walk, fourier, ports = _dependencies(source_walk, 2)
    ordinary = _snapshot_program(source_walk, ports)
    owned: dict[FunctionRecord, str] = {}

    def wrap(kind: str, program: ProgramRecord) -> ComponentFactory:
        def factory(
            name: str,
            registers: tuple[Register, ...] | None,
            arguments: Mapping[str, ResolvedArgument],
        ) -> ProgramRecord:
            assert not arguments and registers == program.functions[0].registers
            result = _rename_program(program, name)
            owned[result.functions[0]] = kind
            return result

        return factory

    def prep_owner(child: FunctionRecord) -> ExactPair:
        assert owned[child] == "prepare"
        return preparation

    def walk_owner(child: FunctionRecord, width: int) -> WalkDependencies:
        assert owned[child] == "walk" and width == 2
        return walk

    def qft_owner(child: FunctionRecord) -> ExactPair:
        assert owned[child] == "fourier"
        return fourier

    factories = {
        **qubitization_qpe_factories(
            preparation_pair=prep_owner,
            walk_dependencies=walk_owner,
            fourier_pair=qft_owner,
        ),
        "fixture.prepare": wrap("prepare", preparation[0]),
        "fixture.walk": wrap("walk", ordinary),
        "fixture.fourier": wrap("fourier", fourier[0]),
    }
    root = ComponentDeclaration(
        "qualtran.bloqs.phase_estimation.qubitization_qpe.QubitizationQPE",
        tuple(
            ComponentArgument(key, ComponentReference(index))
            for key, index in (("ctrl_state_prep", 1), ("walk", 2), ("qft_inv", 3))
        ),
    )
    entries = (
        ComponentLibraryEntry(0, root),
        *tuple(
            ComponentLibraryEntry(
                index,
                ComponentDeclaration(
                    "fixture." + kind, registers=program.functions[0].registers
                ),
            )
            for index, kind, program in (
                (1, "prepare", preparation[0]),
                (2, "walk", ordinary),
                (3, "fourier", fourier[0]),
            )
        ),
    )
    library = ComponentLibrary("native fixture", entries)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "qualtran", None)
        patch.setitem(sys.modules, "cirq", None)
        record = resolve_component_program(library, 0, factories)
        assert not verify_program_record(record)
        bound = bind_register_program(
            record, ((2,), (3,)), clean=(0, 1, 4, 5), allow_workspace_outputs=True
        )
        circuit = Circuit(bound.circuit.n_wires)
        circuit.append(
            _BoundBlockOperation(bound.circuit.instructions, bound.circuit.n_wires)
        )
        assert (
            circuit.to_ir().to_dict()["instructions"]
            == bound.circuit.to_dict()["instructions"]
        )
    direct = _programs_from_pairs(preparation, walk, fourier, ports)[0]
    expected = bind_register_program(
        direct, ((2,), (3,)), clean=(0, 1, 4, 5), allow_workspace_outputs=True
    )
    assert bound.circuit.to_json() == expected.circuit.to_json()
