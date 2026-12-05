"""Compare explicit Hamiltonian GQSP constructor ownership to unchanged source."""

import json
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import replace
from importlib import import_module
from itertools import product
from typing import Any

import pytest
import torch

from tests._reference_dependencies import unavailable_reference

try:
    import cirq as cirq
except ModuleNotFoundError as _reference_import_error:
    unavailable_reference(_reference_import_error)

from examples.algorithms.binary_field_arithmetic import FieldOperation
from flagquantum import Circuit
from flagquantum.compiler.formats.legacy_component_resolution import (
    ComponentFactory,
    ResolvedArgument,
    resolve_component_program,
)
from flagquantum.compiler.formats.legacy_hamiltonian_gqsp_factories import (
    HamiltonianGQSPContext,
    hamiltonian_gqsp_factories,
)
from flagquantum.compiler.formats.legacy_word_factories import _rename_program
from flagquantum.compiler.registers.phase.hamiltonian_gqsp_component import (
    hamiltonian_gqsp_component_program,
)
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir import CircuitIR
from flagquantum.core.ir.program import (
    FunctionRecord,
    ProgramRecord,
    verify_program_record,
)
from flagquantum.core.ir.program.registers import Register
from flagquantum.ecosystem._generalized_qsp_component_library import (
    generalized_qsp_library_factories,
)
from flagquantum.ecosystem.cirq._register_graph import _leaf_program
from flagquantum.errors import SerializationError
from tests.unit.measurement_checks import forced_branch
from tests.unit.test_cirq_decomposition_file import locked_source as locked_source
from tests.unit.test_generalized_qsp_component_library import (
    _assert_source_call_operands,
)
from tests.unit.test_hamiltonian_gqsp import _source
from tests.unit.test_legacy_arithmetic_factories import _factories, _library

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]
_KEY = "qualtran.bloqs.hamiltonian_simulation.hamiltonian_simulation_by_gqsp.HamiltonianSimulationByGQSP"


def test_retained_hamiltonian_junk_is_owned_coherent_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.registers.component_gate_function import bit_gate_function
    from flagquantum.core.ir import Instruction
    from flagquantum.core.ir.program.register_types import quantum_bit_type
    from tests.unit.test_multiplexed_source_binding import logical_operator

    bit = quantum_bit_type()
    prep_ports = (Register("selection", bit), Register("junk", bit))
    processor_ports = (Register("signal", bit), Register("selection", bit))
    prepare = ProgramRecord(
        (
            bit_gate_function(
                "prepare",
                prep_ports,
                CircuitIR(
                    2,
                    (
                        Instruction("h", (0,)),
                        Instruction("cx", (0, 1)),
                    ),
                ),
            ),
        )
    )
    unprepare = ProgramRecord(
        (
            bit_gate_function(
                "unprepare",
                prep_ports,
                CircuitIR(
                    2,
                    (
                        Instruction("cx", (0, 1)),
                        Instruction("h", (0,)),
                    ),
                ),
            ),
        )
    )
    processor = ProgramRecord(
        (
            bit_gate_function(
                "processor",
                processor_ports,
                CircuitIR(2, (Instruction("cx", (0, 1)),)),
            ),
        )
    )
    record = hamiltonian_gqsp_component_program(
        processor,
        prepare,
        unprepare,
        junk_names=("junk",),
        retain_junk=True,
    )
    assert verify_program_record(record) == ()
    assert record.functions[0].registers == (*processor_ports, prep_ports[1])
    assert all(
        op.opcode not in ("allocate_register", "free_register")
        for block in record.functions[0].blocks
        for op in block.operations
    )
    q = cirq.LineQubit.range(3)
    original = cirq.Circuit(
        cirq.H(q[1]),
        cirq.CNOT(q[1], q[2]),
        cirq.CNOT(q[0], q[1]),
        cirq.CNOT(q[1], q[2]),
        cirq.H(q[1]),
    )
    expected = torch.as_tensor(original.unitary(qubit_order=q), dtype=torch.complex128)
    with monkeypatch.context() as patch:
        patch.setitem(__import__("sys").modules, "qualtran", None)
        patch.setitem(__import__("sys").modules, "cirq", None)
        bound = bind_register_program(record, ((0,), (1,), (2,)))
        assert bound.outputs == ((0,), (1,), (2,)) and not bound.events
        torch.testing.assert_close(
            logical_operator(bound.circuit, 3),
            expected,
            atol=3e-15,
            rtol=0,
        )
        initial = torch.zeros(8, dtype=torch.complex128)
        initial[0], initial[4] = 0.6, torch.tensor(0.8j, dtype=torch.complex128)
        circuit = Circuit(3, inputs=initial, dtype=torch.complex128).append(
            FieldOperation(3, bound.circuit.instructions)
        )
        torch.testing.assert_close(circuit.state().flatten(), expected @ initial)
        # Nonzero junk stays explicit and coherent, including across repeated calls.
        assert float(circuit.state().flatten()[1::2].abs().square().sum()) > 0.63
        circuit.append(FieldOperation(3, bound.circuit.instructions))
        torch.testing.assert_close(
            circuit.state().flatten(), initial, atol=3e-15, rtol=0
        )
    literal = hamiltonian_gqsp_component_program(
        processor,
        prepare,
        unprepare,
        junk_names=("junk",),
    )
    literal_bound = bind_register_program(literal, ((0,), (1,)), clean=(2,))
    assert literal_bound.circuit.instructions == bound.circuit.instructions
    assert len(literal_bound.events) == 2


def _capture(source: Any, name: str) -> ProgramRecord:
    from flagquantum.compiler.formats.legacy_registers import deserialize_registers

    registers = deserialize_registers(
        import_module("qualtran.serialization.registers")
        .registers_to_proto(source.signature)
        .SerializeToString()
    )
    record = _leaf_program(source, name, registers)
    return record if isinstance(record, ProgramRecord) else ProgramRecord((record,))


def _context(source: Any) -> tuple[ProgramRecord, HamiltonianGQSPContext]:
    walk = _capture(source.walk_operator, "walk")
    inverse = _capture(source.walk_operator.adjoint(), "inverse_walk")
    positive = (
        _capture(source.walk_operator.controlled(), "positive_walk"),
        _capture(source.walk_operator.adjoint().controlled(), "positive_inverse_walk"),
    )
    factory = next(
        iter(
            generalized_qsp_library_factories(
                child_owner=lambda _: (walk, inverse),
                positive_child_owner=lambda _: positive,
            ).values()
        )
    )
    processor = factory(
        "processor",
        None,
        {
            "U": walk.functions[0],
            "P": source.gqsp.P,
            "Q": source.gqsp.Q,
            "negative_power": source.gqsp.negative_power,
            "precision": source.gqsp.precision,
        },
    )
    assert isinstance(processor, ProgramRecord)
    prepare = source.walk_operator.prepare
    return walk, HamiltonianGQSPContext(
        processor,
        (_capture(prepare, "prepare"), _capture(prepare.adjoint(), "unprepare")),
        tuple(r.name for r in prepare.junk_registers),
    )


@pytest.mark.parametrize("time", (0.15, -0.15))
def test_actual_gqsp_retained_junk_matches_full_source_operator(time: float) -> None:
    from tests.unit.test_multiplexed_source_binding import logical_operator

    source = _source(time, 0.05)
    _, context = _context(source)
    record = hamiltonian_gqsp_component_program(
        context.gqsp,
        *context.prepare_pair,
        junk_names=context.junk_names,
        retain_junk=True,
    )
    assert verify_program_record(record) == ()
    bound = bind_register_program(record, ((0,), (1,), (2,), (3,)), clean=(4, 5, 6))
    assert bound.outputs == ((0,), (1,), (2,), (3,))
    q = cirq.LineQubit.range(4)
    prepare = cirq.MatrixGate(source.walk_operator.prepare.tensor_contract())
    processor = cirq.MatrixGate(source.gqsp.tensor_contract())
    expected = torch.as_tensor(
        cirq.Circuit(
            prepare(q[1], q[3]),
            processor(*q[:3]),
            cirq.inverse(prepare)(q[1], q[3]),
        ).unitary(qubit_order=q),
        dtype=torch.complex128,
    )
    torch.testing.assert_close(
        logical_operator(bound.circuit, 4),
        expected,
        atol=2e-11,
        rtol=0,
    )
    # The literal source allocates zero junk and then applies its clean effect.
    # Compare that selected tensor independently of the full retained operator.
    projected = torch.as_tensor(source.tensor_contract(), dtype=torch.complex128)
    torch.testing.assert_close(expected[::2, ::2], projected, atol=2e-11, rtol=0)


def _bound_check(
    source: Any, program: ProgramRecord, monkeypatch: pytest.MonkeyPatch
) -> Counter[str]:
    try:
        import cirq
    except ModuleNotFoundError as _reference_import_error:
        unavailable_reference(_reference_import_error)

    assert verify_program_record(program) == ()
    program = _rename_program(program, "main")
    _assert_source_call_operands(source, program)
    # Reversed data placement and a coherent spectator expose register/phase errors.
    ports = ((0,), (3,), (2,))
    bound = bind_register_program(program, ports, clean=(4, 5, 6), borrowed=(1,))
    assert bound.outputs == ports
    expected = torch.tensor(
        cirq.Circuit(
            cirq.MatrixGate(source.decompose_bloq().tensor_contract()).on(
                *(cirq.LineQubit(q) for q in (0, 3, 2))
            )
        ).unitary(qubit_order=cirq.LineQubit.range(4)),
        dtype=torch.complex128,
    )
    counts = Counter(op.name for op in bound.circuit.instructions)
    stride = 1 << (bound.circuit.n_wires - 4)
    measured = counts["measure"]
    with monkeypatch.context() as patch:
        patch.setitem(__import__("sys").modules, "qualtran", None)
        patch.setitem(__import__("sys").modules, "cirq", None)
        ir = CircuitIR.from_json(bound.circuit.to_json())
        for column in range(16):
            state = torch.zeros(1 << ir.n_wires, dtype=torch.complex128)
            state[column * stride] = 1
            target = torch.zeros_like(state)
            target[::stride] = expected[:, column] / 2 ** (measured / 2)
            for history in product((0, 1), repeat=measured):
                torch.testing.assert_close(
                    forced_branch(state, ir.instructions, history),
                    target,
                    atol=1e-11,
                    rtol=0,
                )
        amplitudes = torch.complex(
            torch.arange(1, 17).double(), torch.arange(16).double() * -3
        )
        amplitudes /= amplitudes.norm()
        state = torch.zeros(1 << ir.n_wires, dtype=torch.complex128)
        state[::stride] = amplitudes
        circuit = Circuit(ir.n_wires, inputs=state, dtype=state.dtype).append(
            FieldOperation(ir.n_wires, ir.instructions)
        )
        assert (
            json.loads(circuit.to_ir().to_json())["instructions"]
            == json.loads(ir.to_json())["instructions"]
        )
        target = torch.zeros_like(state)
        target[::stride] = expected @ amplitudes
        if measured:
            from flagquantum.dynamic import DynamicCircuit
            from flagquantum.runtime.dynamic.execution import run_dynamic

            dynamic = DynamicCircuit(ir.n_wires, inputs=state, dtype=state.dtype)
            dynamic.append(FieldOperation(ir.n_wires, ir.instructions))
            result = run_dynamic(dynamic, shots=3, seed=17, strategy="trajectory")
            torch.testing.assert_close(
                result.final_states.reshape(3, -1),
                target.expand(3, -1),
                atol=1e-11,
                rtol=0,
            )
        else:
            torch.testing.assert_close(
                circuit.state().flatten(), target, atol=1e-11, rtol=0
            )
    live: set[int] = set()
    for event in bound.events:
        if event.kind == "allocate":
            live.update(event.qubits)
        else:
            live.difference_update(event.qubits)
    assert not live
    return counts


@pytest.mark.parametrize("time,precision", [(0.15, 0.05), (-0.15, 0.05), (0.75, 1e-5)])
@pytest.mark.parametrize("depth", [0, 1, 2])
def test_source_constructor_library_and_exact_cleanup(
    time: float, precision: float, depth: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(time, precision)
    walk, context = _context(source)
    library = _library(source, depth)
    seen = []

    def owner(
        child: FunctionRecord, t: ResolvedArgument, eps: ResolvedArgument
    ) -> HamiltonianGQSPContext:
        assert child.registers == walk.functions[0].registers
        assert t == time and eps == precision
        seen.append((t, eps))
        return context

    # Exact source-selected children are captured at the SDK boundary, then replaced
    # by complete native definitions before resolving the source-free constructor.
    children = (
        source.walk_operator,
        source.walk_operator.block_encoding,
        source.walk_operator.prepare,
        source.walk_operator.block_encoding.select,
    )
    factories: dict[str, ComponentFactory] = dict(_factories())
    for child in children:
        key = type(child).__module__ + "." + type(child).__qualname__
        child_program = _capture(child, "owned_child")

        def bind(
            name: str,
            registers: tuple[Register, ...] | None,
            arguments: Mapping[str, ResolvedArgument],
            record: ProgramRecord = child_program,
        ) -> ProgramRecord:
            assert registers == record.functions[0].registers
            return _rename_program(record, name)

        factories[key] = bind
    factories.update(hamiltonian_gqsp_factories(owner))
    with monkeypatch.context() as patch:
        patch.setitem(__import__("sys").modules, "qualtran", None)
        program = resolve_component_program(library, 0, factories)
    assert seen == [(time, precision)]
    counts = _bound_check(source, program, monkeypatch)
    assert counts["measure"] == 0


def test_constructor_context_replacement_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(0.15, 0.05)
    walk, context = _context(source)
    args: dict[str, ResolvedArgument] = {
        "walk_operator": walk.functions[0],
        "t": source.t,
        "precision": source.precision,
    }
    first = hamiltonian_gqsp_factories(lambda *_: context)[_KEY](
        "simulation", None, args
    )
    second = hamiltonian_gqsp_factories(lambda *_: replace(context))[_KEY](
        "simulation", None, args
    )
    assert first == second
    assert isinstance(first, ProgramRecord)
    _bound_check(source, first, monkeypatch)
    with pytest.raises(SerializationError, match="walk, time"):
        hamiltonian_gqsp_factories(lambda *_: context)[_KEY](
            "simulation", None, {"walk_operator": walk.functions[0]}
        )
    with pytest.raises(SerializationError, match="walk ports"):
        hamiltonian_gqsp_factories(
            lambda *_: replace(context, gqsp=context.prepare_pair[0])
        )[_KEY]("simulation", None, args)
    with pytest.raises(SerializationError, match="register signature"):
        hamiltonian_gqsp_factories(lambda *_: context)[_KEY]("simulation", (), args)
    for names in (("junk", "junk"), ("missing",), ("selection",)):
        with pytest.raises(ValueError):
            hamiltonian_gqsp_component_program(
                context.gqsp, *context.prepare_pair, junk_names=names
            )
    with pytest.raises(ValueError, match="nonempty logical"):
        hamiltonian_gqsp_component_program(
            ProgramRecord(()), *context.prepare_pair, junk_names=context.junk_names
        )


@pytest.mark.parametrize("time,precision", [(0.15, 0.05), (-0.15, 0.05), (0.75, 1e-5)])
def test_native_numerical_injection_matches_actual_source(
    time: float, precision: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    try:
        import numpy as np
    except ModuleNotFoundError as _reference_import_error:
        unavailable_reference(_reference_import_error)

    from flagquantum.algorithms.primitives.black_box_prepare import BlackBoxPrepare
    from flagquantum.algorithms.primitives.hamiltonian_gqsp import HamiltonianGQSP
    from flagquantum.core.ir import Instruction
    from flagquantum.ecosystem._hamiltonian_gqsp_component_library import (
        HamiltonianGQSPBinding,
        hamiltonian_gqsp_library_factories,
    )

    source = _source(time, precision)
    walk, context = _context(source)

    def forbidden_flat_emitter(*args: object) -> tuple[Instruction, ...]:
        raise AssertionError("Typed component binding must not call flat emitters")

    prepare = BlackBoxPrepare(
        (("selection", 1),), (("junk", 1),), forbidden_flat_emitter, 2.0
    )
    model = HamiltonianGQSP(
        (("selection", 1), ("target", 1)),
        forbidden_flat_emitter,
        prepare,
        time,
        precision,
    )
    binding = HamiltonianGQSPBinding(
        model,
        (walk, _capture(source.walk_operator.adjoint(), "inverse_walk")),
        (
            _capture(source.walk_operator.controlled(), "positive_walk"),
            _capture(
                source.walk_operator.adjoint().controlled(), "positive_inverse_walk"
            ),
        ),
        context.prepare_pair,
        context.junk_names,
    )
    np.testing.assert_array_equal(model.coefficients, source.approx_cos)
    np.testing.assert_array_equal(model.gqsp.q, source.gqsp.Q)
    assert (
        model.degree == source.degree and model.gqsp.precision == source.gqsp.precision
    )
    arguments: dict[str, ResolvedArgument] = {
        "walk_operator": walk.functions[0],
        "t": time,
        "precision": precision,
    }
    with monkeypatch.context() as patch:
        patch.setitem(__import__("sys").modules, "qualtran", None)
        patch.setitem(__import__("sys").modules, "cirq", None)
        program = hamiltonian_gqsp_library_factories(lambda *_: binding)[_KEY](
            "main", None, arguments
        )
    assert isinstance(program, ProgramRecord)
    _bound_check(source, program, monkeypatch)
    wrong = replace(binding, model=replace(model, time=time + 1))
    with pytest.raises(SerializationError, match="numerical model context"):
        hamiltonian_gqsp_library_factories(lambda *_: wrong)[_KEY](
            "main", None, arguments
        )


def test_junk_free_source_matrix_context_and_original_codec_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        import numpy as np
    except ModuleNotFoundError as _reference_import_error:
        unavailable_reference(_reference_import_error)
    from qualtran.bloqs.for_testing.random_select_and_prepare import (
        random_qubitization_walk_operator,
    )
    from qualtran.bloqs.hamiltonian_simulation.hamiltonian_simulation_by_gqsp import (
        HamiltonianSimulationByGQSP,
    )

    walk, _ = random_qubitization_walk_operator(
        1, 1, random_state=np.random.RandomState(42)
    )
    source = HamiltonianSimulationByGQSP(walk, t=0.15, precision=0.05)
    assert not source.walk_operator.prepare.junk_registers
    # Keep the original serializer failure distinct from executable typed SDK views.
    with pytest.raises(ValueError, match="Object arrays cannot be saved"):
        _library(source, 0)
    _, context = _context(source)
    assert context.junk_names == ()
    program = hamiltonian_gqsp_component_program(
        context.gqsp, *context.prepare_pair, junk_names=()
    )
    _bound_check(source, program, monkeypatch)


def test_actual_symbolic_hamiltonian_retains_always_and_complete_prepare(
    locked_source: Any,
) -> None:
    from qualtran import DecomposeTypeError
    from qualtran.bloqs.hamiltonian_simulation.hamiltonian_simulation_by_gqsp import (
        _symbolic_hamsim_by_gqsp,
    )

    from flagquantum.compiler.formats.legacy_hamiltonian_gqsp_factories import (
        HamiltonianGQSPContext,
        hamiltonian_gqsp_factories,
    )
    from flagquantum.compiler.registers.component_definition_match import (
        matches_component_definition,
    )
    from flagquantum.compiler.registers.phase.hamiltonian_gqsp_component import (
        hamiltonian_gqsp_component_program,
    )
    from flagquantum.ecosystem._default_linear_combination_oracles import _signature
    from flagquantum.ecosystem._packed_oracle_component_library import (
        packed_oracle_library_factories,
    )
    from tests.unit.test_component_hierarchy_control import compare_layers
    from tests.unit.test_hubbard_stored_graph import source_terminals
    from tests.unit.test_sparse_chemistry_prepare_component import bind_used_workspace

    source = _symbolic_hamsim_by_gqsp.make()
    prepare = source.walk_operator.prepare
    factories = packed_oracle_library_factories()
    pair = tuple(
        resolve_component_program(_library(child, 0), 0, factories)
        for child in (prepare, prepare.adjoint())
    )
    assert len(prepare.decompose_bloq().bloq_instances) == 35
    # Only the symbolic signal processor genuinely lacks a source body. Its
    # available PREPARE directions must not be replaced with declarations.
    with pytest.raises(DecomposeTypeError):
        source.gqsp.decompose_bloq()
    processor = ProgramRecord(
        (
            FunctionRecord(
                "symbolic_gqsp", (), registers=tuple(_signature(source.gqsp.signature))
            ),
        )
    )
    record = hamiltonian_gqsp_component_program(
        processor,
        *pair,
        junk_names=tuple(register.name for register in prepare.junk_registers),
    )
    assert verify_program_record(record) == ()
    pairs = compare_layers(record, source, source_terminals(record))
    assert sum(type(child).__name__ == "Always" for child in pairs.values()) == 2
    assert len(record.functions[0].blocks[0].operations) == 5
    assert sum(not function.blocks for function in record.functions) == 1
    context = HamiltonianGQSPContext(
        processor, (pair[0], pair[1]), tuple(r.name for r in prepare.junk_registers)
    )
    walk = source.walk_operator
    constructors = hamiltonian_gqsp_factories(lambda child, t, eps: context)
    # Constructor references are typed declarations only. The explicit context
    # supplies the actual PREPARE pair and the genuine symbolic GQSP leaf.
    for child in (
        walk,
        walk.block_encoding,
        walk.prepare,
        walk.block_encoding.select,
    ):
        constructors[type(child).__module__ + "." + type(child).__qualname__] = (
            lambda name, registers, arguments: ProgramRecord(
                (FunctionRecord(name, (), registers=registers),)
            )
        )
    library = _library(source, 0)
    restored = resolve_component_program(library, 0, constructors)
    assert matches_component_definition(restored, restored.functions[0].name, record)
    compare_layers(restored, source, source_terminals(restored))
    with pytest.raises(ValueError, match="requires component bodies"):
        bind_used_workspace(record, allow_workspace_outputs=True)


@pytest.mark.parametrize("width", (1, 2))
def test_retained_gqsp_powers_compose_qpe_and_exact_erasure(
    width: int,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    import sys

    from flagquantum.compiler.registers.bits.on_each import on_each_word_program
    from flagquantum.compiler.registers.component_adjoint import adjoint_component_calls
    from flagquantum.compiler.registers.component_gate_function import bit_gate_function
    from flagquantum.compiler.registers.component_power import power_word_program
    from flagquantum.compiler.registers.phase.hamiltonian_gqsp_component import (
        retained_hamiltonian_gqsp_pair,
    )
    from flagquantum.compiler.registers.phase.phase_estimation_component import (
        phase_estimation_program,
    )
    from flagquantum.compiler.registers.phase.textbook_qft_component import (
        textbook_qft_program,
    )
    from flagquantum.compiler.registers.phase.window_component import (
        rectangular_window_program,
    )
    from flagquantum.core.ir import Instruction
    from flagquantum.core.ir.program.register_types import quantum_bit_type
    from tests.unit.test_multiplexed_source_binding import logical_operator

    source = _source(0.15, 0.05)
    _, context = _context(source)
    processor = _capture(source.gqsp.controlled(), "controlled_processor")
    inverse_processor = _capture(
        source.gqsp.adjoint().controlled(), "inverse_processor"
    )
    forward, inverse = retained_hamiltonian_gqsp_pair(
        (processor, inverse_processor),
        context.prepare_pair,
        junk_names=context.junk_names,
    )
    powers = tuple(
        tuple(
            power_word_program(
                renamed.functions[0], 2**index, definitions=renamed.functions[1:]
            )
            for record in (forward, inverse)
            for renamed in (_rename_program(record, "controlled_evolution"),)
        )
        for index in range(width)
    )
    preparation = rectangular_window_program(width)
    hadamard = bit_gate_function(
        "hadamard",
        (Register("q", quantum_bit_type()),),
        CircuitIR(1, (Instruction("h", (0,)),)),
    )
    each = on_each_word_program(width, hadamard)
    erasure = adjoint_component_calls(preparation, ((each, each),))
    fourier = textbook_qft_program(width, adjoint=True)
    targets = forward.functions[0].registers
    assert targets is not None
    targets = targets[1:]
    record = phase_estimation_program(
        preparation,
        tuple(pair[0] for pair in powers),
        fourier,
        targets,
    )
    inverse_record = phase_estimation_program(
        preparation,
        tuple(pair[0] for pair in powers),
        fourier,
        targets,
        adjoint=True,
        inverse_pairs=(
            (preparation, erasure),
            *((pair[0], pair[1]) for pair in powers),
            (fourier, textbook_qft_program(width)),
        ),
    )
    assert verify_program_record(record) == verify_program_record(inverse_record) == ()
    q = cirq.LineQubit.range(width + 4)
    target = q[width:]
    prepare = cirq.MatrixGate(source.walk_operator.prepare.tensor_contract())
    processor_gate = cirq.MatrixGate(source.gqsp.tensor_contract())
    evolution = cirq.Circuit(
        prepare(target[1], target[3]),
        processor_gate(*target[:3]),
        cirq.inverse(prepare)(target[1], target[3]),
    ).unitary(qubit_order=target)
    expected_circuit = cirq.Circuit(cirq.H.on_each(*q[:width]))
    for index, control in enumerate(reversed(q[:width])):
        for _ in range(2**index):
            expected_circuit.append(
                cirq.MatrixGate(evolution).controlled().on(control, *target)
            )
    expected_circuit.append(cirq.qft(*q[:width], inverse=True))
    expected = torch.as_tensor(
        expected_circuit.unitary(qubit_order=q), dtype=torch.complex128
    )
    for name in ("qualtran", "cirq", "kickmix"):
        monkeypatch.setitem(sys.modules, name, None)
    scratch = tuple(range(width + 4, width + 9))
    bound = bind_register_program(
        record,
        tuple((i,) for i in range(width, width + 4)),
        clean=(*range(width), *scratch),
        allow_workspace_outputs=True,
    )
    erased = bind_register_program(
        inverse_record,
        (tuple(range(width)), *tuple((i,) for i in range(width, width + 4))),
        clean=scratch,
        input_ownership=tuple((i, False) for i in range(width)),
    )
    actual = logical_operator(bound.circuit, width + 4)
    torch.testing.assert_close(actual[:, :16], expected[:, :16], atol=4e-11, rtol=0)
    initial = torch.zeros(1 << (width + 9), dtype=torch.complex128)
    initial[0], initial[1 << 5] = 0.6, torch.tensor(0.8j, dtype=torch.complex128)
    gates = (*bound.circuit.instructions, *erased.circuit.instructions)
    measurements = sum(g.name == "measure" for g in gates)
    record_property(
        "forward_primitive_inventory",
        dict(Counter(g.name for g in bound.circuit.instructions)),
    )
    record_property(
        "roundtrip_primitive_inventory", dict(Counter(g.name for g in gates))
    )
    record_property("physical_wires", bound.circuit.n_wires)
    record_property("all_history_measurements", measurements)
    record_property("source_power_call_model", tuple(2**i for i in range(width)))
    record_property(
        "source_qec_model",
        "Unavailable for fixture-specific Select without a cost owner",
    )
    from math import sqrt

    from tests.unit.measurement_certificate import certify_erasure_histories

    assert (
        certify_erasure_histories(gates, n_wires=width + 9, zero_wires=scratch)
        == measurements
    )
    histories = (
        product((0, 1), repeat=measurements)
        if measurements <= 8
        else ((0,) * measurements, (1,) * measurements)
    )
    for history in histories:
        torch.testing.assert_close(
            forced_branch(initial, gates, history) * sqrt(2**measurements),
            initial,
            atol=5e-11,
            rtol=0,
        )
    circuit = Circuit(bound.circuit.n_wires, inputs=initial, dtype=torch.complex128)
    circuit.append(FieldOperation(bound.circuit.n_wires, gates))
    assert circuit.to_ir().instructions == gates
    from flagquantum.dynamic import DynamicCircuit
    from flagquantum.runtime.dynamic.execution import run_dynamic

    dynamic = DynamicCircuit(
        bound.circuit.n_wires, inputs=initial, dtype=torch.complex128
    )
    dynamic.append(FieldOperation(bound.circuit.n_wires, gates))
    result = run_dynamic(dynamic, shots=2, seed=17, strategy="trajectory")
    torch.testing.assert_close(
        result.final_states.reshape(2, -1), initial.expand(2, -1), atol=5e-11, rtol=0
    )
