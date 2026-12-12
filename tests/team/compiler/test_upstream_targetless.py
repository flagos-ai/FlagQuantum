"""Check native target-independent optimization through source lowering."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.compiler import compile, pipeline
from flagquantum.compiler.pipeline import _compile_targetless
from flagquantum.core.ir.circuit import CircuitIR, Instruction

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("explicit", [False, True])
def test_targetless_compilation_preserves_phase_and_wire_order(
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = fq.Circuit(3, dtype=torch.complex128).ry(2, 0.13).rx(2, -0.87).ry(2, 0.49)
    source.cx(2, 1).s(0).swap(0, 2)
    initial = torch.tensor([1, 0, 2j, 0, 0, 3 + 4j, 0, 0], dtype=torch.complex128)
    initial /= torch.linalg.vector_norm(initial)
    if explicit:
        monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    else:
        monkeypatch.delenv("FQ_RUST_STATIC_PIPELINE", raising=False)
    with patch.object(
        pipeline,
        "_optimize_to_fixed_point",
        side_effect=AssertionError(
            "the installed compiler should use the native pipeline"
        ),
    ):
        compiled = fq.compile(source)

    assert compiled.metadata["optimization"] == {"level": 2}
    assert compiled.n_wires == source.n_qubits
    expected = fq.run(source, initial_state=initial).statevector()
    actual = fq.run(fq.Circuit.from_ir(compiled), initial_state=initial).statevector()
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("explicit", [False, True])
def test_public_targetless_optimization_uses_the_installed_native_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = fq.Circuit(3, dtype=torch.complex128).h(0).cx(0, 2).h(1).h(1)
    source.rz(2, 0.17).x(0).x(0)
    if explicit:
        monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    else:
        monkeypatch.delenv("FQ_RUST_STATIC_PIPELINE", raising=False)

    with patch.object(
        pipeline,
        "_optimize_to_fixed_point",
        side_effect=AssertionError(
            "installed optimize() should use the native pipeline"
        ),
    ):
        optimized = pipeline.optimize(source)

    assert optimized.metadata["optimization"] == {"level": 2}
    assert (
        optimized.metadata["runtime_config"]
        == pipeline._lower_source(source)[0].metadata["runtime_config"]
    )
    torch.testing.assert_close(
        fq.run(fq.Circuit.from_ir(optimized)).statevector(),
        fq.run(source).statevector(),
        atol=1e-9,
        rtol=1e-9,
    )


def test_public_targetless_optimization_runs_admitted_passes_in_the_native_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    source = fq.Circuit(2).x(0).x(0).h(1).to_ir()
    rounds: list[tuple[str, ...]] = []

    def observe(program: CircuitIR) -> CircuitIR:
        rounds.append(tuple(op.name for op in program))
        return program

    with patch.object(
        pipeline,
        "_optimize_to_fixed_point",
        side_effect=AssertionError(
            "admitted passes should use the native fixed-point path"
        ),
    ):
        optimized = pipeline.optimize(source, passes={"example.observe": observe})

    assert rounds == [("h",), ("h",)]
    assert optimized.metadata["admitted_passes"] == ["example.observe"]
    assert (
        optimized.metadata["runtime_config"]
        == pipeline._lower_source(source)[0].metadata["runtime_config"]
    )
    assert [op.name for op in optimized] == ["h"]


def test_targetless_compilation_preserves_asymmetric_custom_matrix() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    matrix = torch.tensor(
        [[1, 0, 0, 0], [0, 0, 0, -1j], [0, 0, 1, 0], [0, 1, 0, 0]],
        dtype=torch.complex128,
    )
    circuit = CircuitIR(
        3, (Instruction("unitary", (2, 0), matrix=matrix),), dtype="complex128"
    )
    compiled = _compile_targetless(circuit)
    for index in range(2**circuit.n_wires):
        prepare = tuple(
            Instruction("x", (wire,))
            for wire in range(circuit.n_wires)
            if index & (1 << (circuit.n_wires - 1 - wire))
        )
        expected = fq.run(replace(circuit, instructions=prepare + circuit.instructions))
        actual = fq.run(replace(compiled, instructions=prepare + compiled.instructions))
        torch.testing.assert_close(
            actual.statevector(), expected.statevector(), atol=1e-9, rtol=1e-9
        )


@pytest.mark.parametrize("guarded", [False, True])
def test_native_encodes_internal_controlled_phase_as_a_logical_matrix(
    guarded: bool,
) -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )

    pytest.importorskip("flagquantum.compiler._native_compiler")
    wires = (2, 0)
    if guarded:
        instructions = (
            Instruction("x", (1,)),
            measurement_instruction(1, classical_bit=0),
            conditional_instruction("csxdg", wires, classical_bit=0),
        )
    else:
        instructions = (Instruction("csxdg", wires),)
    source = CircuitIR(3, instructions, dtype="complex128")
    compiled = _compile_targetless(source, optimization_level=1)
    (matrix_gate,) = (op for op in compiled if op.name == "unitary")
    assert matrix_gate.wires == wires
    if guarded:
        assert matrix_gate.metadata["conditions"] == ((0, 1),)
        probe = (Instruction("x", (2,)), Instruction("h", (0,)))
        source = replace(source, instructions=probe + source.instructions)
        compiled = replace(compiled, instructions=probe + compiled.instructions)
        expected = fq.run(source, shots=16, options=fq.ExecutionOptions(seed=19))
        actual = fq.run(compiled, shots=16, options=fq.ExecutionOptions(seed=19))
        torch.testing.assert_close(actual.samples, expected.samples)
    else:
        for index in range(8):
            prepare = tuple(
                Instruction("x", (wire,))
                for wire in range(3)
                if index & (1 << (2 - wire))
            )
            expected = fq.run(
                replace(source, instructions=prepare + source.instructions)
            )
            actual = fq.run(
                replace(compiled, instructions=prepare + compiled.instructions)
            )
            torch.testing.assert_close(
                actual.statevector(), expected.statevector(), atol=1e-12, rtol=0
            )


def test_targetless_preserves_named_expressions_and_gradients() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    angle = fq.Parameter("θ")
    offset = fq.Parameter("offset")
    expression = 0.2 + angle * offset
    source = fq.Circuit(2, dtype=torch.complex128)
    source.x(1).x(1).h(0).ry(0, expression).cx(0, 1).rz(1, angle)
    compiled = _compile_targetless(source)
    assert len(compiled.instructions) < len(source.to_ir().instructions)
    assert any(op.params.get("theta") is expression for op in compiled)
    value = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
    inputs = {angle.name: value, offset.name: -0.41}
    actual = fq.run(fq.Circuit.from_ir(compiled), inputs=inputs).statevector()
    expected = fq.run(source, inputs=inputs).statevector()
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    observed = torch.autograd.grad(actual.real[0, 0], value)[0]
    reference = torch.autograd.grad(expected.real[0, 0], value)[0]
    torch.testing.assert_close(observed, reference, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("guarded", [False, True])
def test_native_rotation_merge_preserves_both_trainable_angles(
    level: int, guarded: bool
) -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )

    pytest.importorskip("flagquantum.compiler._native_compiler")
    left = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    right = torch.tensor(-0.2, dtype=torch.float64, requires_grad=True)
    if guarded:
        instructions = (
            measurement_instruction(0, classical_bit=0),
            conditional_instruction("ry", 1, params={"theta": left}, classical_bit=0),
            conditional_instruction("ry", 1, params={"theta": right}, classical_bit=0),
        )
    else:
        instructions = (
            Instruction("x", (1,)),
            Instruction("ry", (1,), params={"theta": left}),
            Instruction("ry", (1,), params={"theta": right}),
            Instruction("x", (1,)),
        )
    source = CircuitIR(2, instructions, dtype="complex128")
    compiled = _compile_targetless(source, optimization_level=level)
    rotations = tuple(op for op in compiled if op.name == "ry")
    assert len(rotations) == 1
    assert rotations[0].wires == (1,)
    if guarded:
        assert rotations[0].metadata["conditions"] == ((0, 1),)
        assert rotations[0].metadata["routing_branch_anchor"] == 1
    else:
        assert not rotations[0].metadata
    assert len(compiled.instructions) == len(instructions) - 1
    merged = rotations[0].params["theta"]
    assert merged.item() == 0.0
    assert torch.autograd.grad(merged, (left, right)) == (1.0, 1.0)


def test_targetless_keeps_a_batched_trainable_angle() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    angle = torch.tensor([0.3, -0.4], dtype=torch.float64, requires_grad=True)
    source = CircuitIR(
        2,
        (
            Instruction("x", (0,)),
            Instruction("x", (0,)),
            Instruction("ry", (0,), params={"theta": angle}),
            Instruction("cx", (0, 1)),
        ),
        dtype="complex128",
    )
    compiled = _compile_targetless(source)
    assert len(compiled.instructions) == 2
    assert compiled.instructions[0].params["theta"] is angle
    options = fq.ExecutionOptions(batch_size=2)
    observed = fq.run(compiled, options=options).statevector()[..., 3].real.sum()
    expected = fq.run(source, options=options).statevector()[..., 3].real.sum()
    torch.testing.assert_close(observed, expected, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(
        torch.autograd.grad(observed, angle)[0],
        torch.autograd.grad(expected, angle)[0],
        atol=1e-9,
        rtol=1e-9,
    )


def test_targetless_pass_resources_can_be_reused_across_compilations() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    circuits = (
        fq.Circuit(3).h(0).cx(0, 2).rz(2, 0.13).cx(0, 2),
        fq.Circuit(2).x(1).ry(1, -0.4).cz(0, 1).rz(1, 0.97),
    )
    sources = tuple(circuit.to_ir() for circuit in circuits)
    expected = tuple(_compile_targetless(source).content_hash for source in sources)

    with ThreadPoolExecutor(max_workers=2) as executor:
        actual = tuple(executor.map(_compile_targetless, sources * 4))

    assert tuple(program.content_hash for program in actual) == expected * 4


@pytest.mark.parametrize("level", [1, 2])
def test_targetless_feedback_preserves_seeded_measurement_order(level: int) -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )

    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = CircuitIR(
        3,
        (
            Instruction("h", (2,)),
            Instruction("h", (0,)),
            measurement_instruction(2, classical_bit=2),
            measurement_instruction(0, classical_bit=0),
            conditional_instruction("x", 1, classical_bit=2),
        ),
        dtype="complex128",
    )
    compiled = _compile_targetless(source, optimization_level=level)
    assert [op.wires for op in compiled if op.name == "measure"] == [(2,), (0,)]
    options = fq.ExecutionOptions(seed=19)
    expected = fq.run(source, shots=64, options=options)
    observed = fq.run(compiled, shots=64, options=options)
    torch.testing.assert_close(observed.samples, expected.samples, rtol=0, atol=0)
    torch.testing.assert_close(
        observed.measurements[1].value, expected.measurements[1].value, rtol=0, atol=0
    )


def test_targetless_feedback_preserves_sparse_readout_and_reset() -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
        reset_instruction,
    )

    pytest.importorskip("flagquantum.compiler._native_compiler")
    controlled_x = torch.tensor(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=torch.complex128,
    )
    source = CircuitIR(
        3,
        (
            Instruction("x", (0,)),
            measurement_instruction(0, classical_bit=2),
            Instruction("x", (2,)),
            conditional_instruction(
                "unitary", (2, 1), classical_bit=2, matrix=controlled_x
            ),
            reset_instruction(0),
            measurement_instruction(1, classical_bit=0),
        ),
        dtype="complex128",
    )

    compiled = _compile_targetless(source)
    result = fq.run(compiled, shots=8)
    assert result.samples.tolist() == [[0, 1, 1]] * 8
    assert result.measurements[1].value.tolist() == [[1, -1, 1]] * 8


def test_targetless_feedback_respects_classical_write_between_inverse_gates() -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )
    from flagquantum.core.classical.dataflow import ClassicalXor

    pytest.importorskip("flagquantum.compiler._native_compiler")
    flip_if_zero = conditional_instruction("x", 1, classical_bit=0, equals=0)
    source = CircuitIR(
        2,
        (
            measurement_instruction(0, classical_bit=0),
            flip_if_zero,
            ClassicalXor((0,), 0, True).instruction(),
            flip_if_zero,
        ),
    )

    compiled = _compile_targetless(source)
    result = fq.run(compiled, shots=8)
    assert result.samples.tolist() == [[0, 1]] * 8
    assert result.measurements[1].value.tolist() == [[1]] * 8


def test_public_feedback_folds_guarded_classical_overwrite_and_reloads_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )
    from flagquantum.core.classical.dataflow import ClassicalXor

    pytest.importorskip("flagquantum.compiler._native_compiler")
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    clear_if_one = ClassicalXor((1,), 1, True).instruction()
    clear_if_one = replace(
        clear_if_one, metadata={**clear_if_one.metadata, "conditions": ((1, 1),)}
    )
    source = CircuitIR(
        2,
        (
            Instruction("h", (0,)),
            measurement_instruction(0, classical_bit=0),
            ClassicalXor((0,), 1).instruction(),
            clear_if_one,
            conditional_instruction("x", 1, classical_bit=1),
            Instruction("h", (0,)),
            measurement_instruction(0, classical_bit=1),
            conditional_instruction("x", 1, classical_bit=1),
        ),
        dtype="complex128",
    )

    compiled = fq.compile(source)
    names = tuple(op.name for op in compiled)
    assert names.count("measure") == 2
    assert names.count("x") == 1
    assert "classical_xor" not in names
    options = fq.ExecutionOptions(seed=19)
    expected = fq.run(source, shots=128, options=options)
    actual = fq.run(compiled, shots=128, options=options)
    assert torch.equal(actual.samples, expected.samples)
    assert torch.equal(actual.measurements[1].value, expected.measurements[1].value)


def test_public_feedback_folds_redundant_disjunctive_clauses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )
    from flagquantum.core.classical.control import instruction_condition_clauses
    from flagquantum.core.classical.dataflow import ClassicalXor

    pytest.importorskip("flagquantum.compiler._native_compiler")
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    source = CircuitIR(
        2,
        (
            Instruction("h", (0,)),
            measurement_instruction(0, classical_bit=0),
            ClassicalXor((), 1, True).instruction(),
            ClassicalXor((), 2, True).instruction(),
            conditional_instruction("x", 1, any_of=({0: 1, 1: 1}, {0: 1, 2: 1})),
        ),
    )
    native = fq.compile(source)
    (condition,) = (
        instruction_condition_clauses(op) for op in native if op.name == "x"
    )
    assert condition == (((0, 1),),)
    result = fq.run(native, shots=32, options=fq.ExecutionOptions(seed=7))
    torch.testing.assert_close(result.samples[:, 0], result.samples[:, 1])


def test_targetless_feedback_binds_named_angles_after_compilation() -> None:
    from math import pi

    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
        reset_instruction,
    )

    pytest.importorskip("flagquantum.compiler._native_compiler")
    angle = fq.Parameter("theta")
    branch_angle = 2 * angle
    source = CircuitIR(
        2,
        (
            Instruction("ry", (0,), params={"theta": angle}),
            measurement_instruction(0, classical_bit=3),
            conditional_instruction(
                "ry", 1, params={"theta": branch_angle}, classical_bit=3
            ),
            reset_instruction(0),
            measurement_instruction(1, classical_bit=0),
        ),
        dtype="complex128",
    )
    compiled = _compile_targetless(source)
    assert any(op.params.get("theta") is angle for op in compiled)
    assert any(op.params.get("theta") is branch_angle for op in compiled)

    for value in (0.0, pi / 2, pi):
        inputs = {"theta": value}
        options = fq.ExecutionOptions(seed=17)
        expected = fq.run(
            fq.Circuit.from_ir(source).bind_parameters(inputs).to_ir(),
            shots=64,
            options=options,
        )
        actual = fq.run(
            fq.Circuit.from_ir(compiled).bind_parameters(inputs).to_ir(),
            shots=64,
            options=options,
        )
        assert torch.equal(actual.samples, expected.samples)
        assert torch.equal(actual.measurements[1].value, expected.measurements[1].value)
        if value == pi / 2:
            assert set(map(tuple, actual.samples.tolist())) == {(0, 0), (0, 1)}


def test_targetless_keeps_wide_matrix_at_its_original_execution_boundary() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    matrix = torch.eye(8, dtype=torch.complex128)
    matrix[[4, 7]] = matrix[[7, 4]]
    opaque = Instruction("unitary", (2, 0, 1), matrix=matrix)
    source = CircuitIR(
        3,
        (
            Instruction("x", (1,)),
            Instruction("x", (1,)),
            Instruction("h", (2,)),
            opaque,
            Instruction("x", (0,)),
            Instruction("x", (0,)),
            Instruction("h", (2,)),
        ),
        dtype="complex128",
    )

    compiled = _compile_targetless(source)

    assert len(compiled.instructions) == 3
    assert compiled.instructions[1] is opaque
    for index in range(8):
        prepare = tuple(
            Instruction("x", (wire,)) for wire in range(3) if index & (1 << (2 - wire))
        )
        actual = fq.run(replace(compiled, instructions=prepare + compiled.instructions))
        expected = fq.run(replace(source, instructions=prepare + source.instructions))
        torch.testing.assert_close(
            actual.statevector(), expected.statevector(), atol=1e-9, rtol=1e-9
        )


def test_targetless_preserves_custom_matrix_autograd() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    angle = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
    c, s = torch.cos(angle), torch.sin(angle)
    matrix = torch.stack((c, -s, s, c)).reshape(2, 2).to(torch.complex128)
    opaque = Instruction("unitary", (0,), matrix=matrix)
    source = CircuitIR(
        2,
        (Instruction("x", (1,)), Instruction("x", (1,)), opaque),
        dtype="complex128",
    )

    compiled = _compile_targetless(source)

    assert len(compiled.instructions) == 1
    assert compiled.instructions[0] is opaque
    actual = fq.run(compiled).statevector()[0, 2].real
    expected = fq.run(source).statevector()[0, 2].real
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, angle, retain_graph=True)[0],
        torch.autograd.grad(expected, angle)[0],
    )


def test_targetless_preserves_phase_with_one_extra_standard_gate() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = fq.Circuit(3, dtype=torch.complex128)
    source.rx(0, 0.1).rx(0, 0.2).rz(1, 0.0).x(2).x(2).h(0).h(2)

    compiled = _compile_targetless(source)

    assert len(compiled.instructions) == 3
    assert all(op.matrix is None for op in compiled)
    for index in range(8):
        prepare = tuple(
            Instruction("x", (wire,)) for wire in range(3) if index & (1 << (2 - wire))
        )
        restored = CircuitIR.from_json(compiled.to_json())
        actual = fq.run(replace(restored, instructions=prepare + restored.instructions))
        ir = source.to_ir()
        expected = fq.run(replace(ir, instructions=prepare + ir.instructions))
        torch.testing.assert_close(
            actual.statevector(), expected.statevector(), atol=1e-9, rtol=1e-9
        )


@pytest.mark.parametrize("axis", ["rx", "rz"])
@pytest.mark.parametrize("separate_phase", [False, True])
def test_targetless_reuses_an_exact_compact_rotation_word(
    axis: str, separate_phase: bool
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = fq.Circuit(2, dtype=torch.complex128)
    rotation = getattr(source, axis)
    rotation(0, 0.1)
    rotation(0, 0.2)
    source.h(0).h(1)
    if separate_phase:
        source.x(1).z(1).x(1).z(1)

    compiled = _compile_targetless(source)
    if not separate_phase:
        assert [op.name for op in compiled if op.wires == (0,)] == [axis, "h"]
    initial = torch.tensor([1, 2j, 3, 4j], dtype=torch.complex128)
    initial /= torch.linalg.vector_norm(initial)
    torch.testing.assert_close(
        fq.run(fq.Circuit.from_ir(compiled), initial_state=initial).statevector(),
        fq.run(source, initial_state=initial).statevector(),
        atol=1e-12,
        rtol=1e-12,
    )


def test_targetless_preserves_scalar_phase_without_a_bound_carrier() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    angle = fq.Parameter("angle")
    source = fq.Circuit(2, dtype=torch.complex128)
    source.x(0).z(0).x(0).z(0).ry(1, angle)

    compiled = _compile_targetless(source)

    assert len(compiled.instructions) == 2
    assert any(op.params.get("theta") is angle for op in compiled)
    for value in (-0.27, 0.61):
        inputs = {"angle": value}
        actual = fq.run(fq.Circuit.from_ir(compiled), inputs=inputs).statevector()
        expected = fq.run(source, inputs=inputs).statevector()
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)


def test_targetless_phase_uses_a_gate_off_the_critical_path() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = fq.Circuit(4, dtype=torch.complex128)
    source.rx(0, 0.3).h(0).ccx(0, 1, 2).ccx(2, 1, 0).h(3)
    compiled = _compile_targetless(source)

    assert sum(op.wires == (3,) for op in compiled) == 2
    assert len(fq.Circuit.from_ir(compiled).layers()) == 3
    for index in range(16):
        prepare = tuple(
            Instruction("x", (wire,)) for wire in range(4) if index & (1 << (3 - wire))
        )
        original = source.to_ir()
        actual = fq.run(replace(compiled, instructions=prepare + compiled.instructions))
        expected = fq.run(
            replace(original, instructions=prepare + original.instructions)
        )
        torch.testing.assert_close(
            actual.statevector(), expected.statevector(), atol=1e-9, rtol=1e-9
        )


@pytest.mark.parametrize("feedback", [False, True])
def test_targetless_records_active_runtime_config_without_mutating_source(
    feedback: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.construction.dynamic import measurement_instruction
    from flagquantum.core.runtime_config import runtime_config

    pytest.importorskip("flagquantum.compiler._native_compiler")
    operations = (Instruction("h", (0,)),)
    if feedback:
        operations += (measurement_instruction(0, classical_bit=1),)
    source = CircuitIR(1, operations, metadata={"owner": "experiment"})

    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    with runtime_config(drawing_style="unicode") as selected:
        compiled = fq.compile(source)

    assert compiled.metadata["runtime_config"] == selected.to_manifest()
    assert compiled.metadata["owner"] == "experiment"
    assert source.metadata == {"owner": "experiment"}


def test_native_compilation_interleaves_custom_passes_until_stable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = fq.Circuit(2).x(0).x(0).h(1).to_ir()
    observed: list[tuple[str, tuple[str, ...]]] = []

    def add_pair_once(program: CircuitIR) -> CircuitIR:
        assert "runtime_config" in program.metadata
        assert "admitted_passes" not in program.metadata
        observed.append(("add", tuple(op.name for op in program)))
        if program.metadata.get("pair_added"):
            return program
        pair = (Instruction("h", (0,)),) * 2
        return replace(
            program,
            instructions=(*program.instructions, *pair),
            metadata={**program.metadata, "pair_added": True},
        )

    def observe(program: CircuitIR) -> CircuitIR:
        observed.append(("observe", tuple(op.name for op in program)))
        return program

    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    compiled = compile(
        source, passes={"example.add_pair": add_pair_once, "example.observe": observe}
    )

    assert observed[:4] == [
        ("add", ("h",)),
        ("observe", ("h", "h", "h")),
        ("add", ("h",)),
        ("observe", ("h",)),
    ]
    assert all(op.wires == (1,) for op in compiled)
    assert compiled.metadata["admitted_passes"] == [
        "example.add_pair",
        "example.observe",
    ]
    assert compiled.metadata["optimization"] == {"level": 2}


@pytest.mark.parametrize("feedback", (False, True))
def test_public_targetless_keeps_barrier_between_original_operations(
    monkeypatch: pytest.MonkeyPatch, feedback: bool
) -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )
    from flagquantum.runtime.options import ExecutionOptions

    pytest.importorskip("flagquantum.compiler._native_compiler")
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    barrier = Instruction(
        "barrier", (0, 2), metadata={"is_dynamic": True, "owner": "caller"}
    )
    operations = (Instruction("h", (2,)),)
    if feedback:
        operations += (measurement_instruction(2, classical_bit=2),)
    operations += (Instruction("x", (0,)), barrier, Instruction("x", (0,)))
    if feedback:
        operations += (conditional_instruction("x", (1,), classical_bit=2),)
    source = CircuitIR(3, operations, dtype="complex128")

    compiled = fq.compile(source)
    untouched = compile(source, optimize=False)

    assert untouched.instructions == source.instructions
    assert "optimization" not in untouched.metadata
    assert tuple(op for op in compiled if op.name == "barrier") == (barrier,)
    assert [op.name for op in compiled if 0 in op.wires] == ["x", "barrier", "x"]

    def executable(ir: CircuitIR) -> CircuitIR:
        return replace(ir, instructions=tuple(op for op in ir if op.name != "barrier"))

    if feedback:
        options = ExecutionOptions(seed=21)
        expected = fq.run(executable(source), shots=128, options=options)
        actual = fq.run(executable(compiled), shots=128, options=options)
        torch.testing.assert_close(actual.samples, expected.samples)
        torch.testing.assert_close(
            actual.measurements[1].value, expected.measurements[1].value
        )
    else:
        expected_state = fq.run(executable(source)).statevector()
        actual_state = fq.run(executable(compiled)).statevector()
        torch.testing.assert_close(actual_state, expected_state)


def test_native_feedback_recompiles_branches_changed_by_custom_pass() -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )

    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = CircuitIR(
        2,
        (
            Instruction("x", (0,)),
            measurement_instruction(0, classical_bit=2),
            conditional_instruction("x", 1, classical_bit=2),
        ),
    )
    seen: list[str] = []

    def flip_guard(program: CircuitIR) -> CircuitIR:
        if program.metadata.get("flipped"):
            return program
        branch = program.instructions[-1]
        assert "routing_branch_anchor" in branch.metadata
        seen.append(branch.name)
        return replace(
            program,
            instructions=(
                *program.instructions[:-1],
                replace(branch, metadata={**branch.metadata, "conditions": ((2, 0),)}),
            ),
            metadata={**program.metadata, "flipped": True},
        )

    compiled = _compile_targetless(source, passes={"example.flip_guard": flip_guard})

    assert seen == ["x"]
    assert fq.run(source, shots=8).samples.tolist() == [[1, 1]] * 8
    assert fq.run(compiled, shots=8).samples.tolist() == [[1, 0]] * 8


def test_native_custom_passes_admit_matrix_results_and_refuse_nonconvergence() -> None:
    from flagquantum.compiler.optimization.pass_manager import PassRegistryError
    from flagquantum.errors import CompilationError

    pytest.importorskip("flagquantum.compiler._native_compiler")
    matrix = torch.eye(4, dtype=torch.complex128)
    matrix[[2, 3]] = matrix[[3, 2]]
    source = CircuitIR(
        2, (Instruction("unitary", (1, 0), matrix=matrix),), dtype="complex128"
    )

    def inspect(program: CircuitIR) -> CircuitIR:
        return program

    def grow(program: CircuitIR) -> CircuitIR:
        return replace(
            program,
            metadata={
                **program.metadata,
                "round": program.metadata.get("round", 0) + 1,
            },
        )

    compiled = _compile_targetless(source, passes={"example.inspect": inspect})
    assert compiled.metadata["admitted_passes"] == ["example.inspect"]
    with pytest.raises(PassRegistryError, match="merge_self_inverse"):
        _compile_targetless(source, passes={"merge_self_inverse": inspect})
    with pytest.raises(CompilationError, match="fixed point"):
        _compile_targetless(source, passes={"example.grow": grow})


@pytest.mark.parametrize("optimization_level", [0, 1, 2, 3])
def test_device_compilation_relegalizes_custom_pass_with_fixed_layout(
    optimization_level: int,
) -> None:
    from flagquantum.compiler._native_target import compile_native_target
    from flagquantum.compiler.topology.directed_topology import DirectedCouplingMap

    pytest.importorskip("flagquantum.compiler._native_compiler")
    device = DirectedCouplingMap(4, ((0, 1), (1, 2), (2, 3)))
    basis = ("sx", "x", "rz", "cx")
    source = fq.Circuit(3, dtype=torch.complex128).h(0).cx(0, 2).to_ir()
    layout = (2, 0, 1)
    observed = []

    def add_operations(program: CircuitIR) -> CircuitIR:
        routed = "native_topology_compilation" in program.metadata
        phase = "after_routing" if routed else "before_routing"
        observed.append(phase)
        if program.metadata.get(phase):
            return program
        if routed:
            assert all(op.name in basis for op in program)
            op = Instruction("cx", (0, 2))
        else:
            op = Instruction("h", (1,))
        return replace(
            program,
            instructions=(*program.instructions, op),
            metadata={**program.metadata, phase: True},
        )

    compiled = compile_native_target(
        source,
        {"coupling_map": device, "basis_gates": basis},
        layout,
        passes={"example.add_operations": add_operations},
        optimization_level=optimization_level,
    )

    assert observed[0] == "before_routing" and observed[-1] == "after_routing"
    info = compiled.metadata["native_topology_compilation"]
    assert info["routed_initial_layout"] == layout
    assert info["workspace_qubits"] == (3,)
    assert compiled.metadata["admitted_passes"] == ["example.add_operations"]
    word = compiled.instructions[: info["native_operation_count"]]
    assert all(op.name in basis for op in word)
    assert all(device.has_edge(*op.wires) for op in word if len(op.wires) == 2)

    expected = fq.Circuit(4, dtype=torch.complex128).h(0).cx(0, 2).h(1).cx(0, 2).to_ir()
    restored = CircuitIR.from_json(compiled.to_json())
    for index in range(8):
        prepare = tuple(
            Instruction("x", (wire,)) for wire in range(3) if index & (1 << (2 - wire))
        )
        actual = fq.run(replace(restored, instructions=prepare + restored.instructions))
        reference = fq.run(
            replace(expected, instructions=prepare + expected.instructions)
        )
        torch.testing.assert_close(
            actual.statevector(), reference.statevector(), atol=1e-9, rtol=1e-9
        )


@pytest.mark.parametrize("optimization_level", [0, 1, 2, 3])
def test_device_compilation_relegalizes_custom_feedback_pass(
    optimization_level: int,
) -> None:
    from flagquantum.compiler._native_target import compile_native_target
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )
    from flagquantum.compiler.topology.directed_topology import DirectedCouplingMap

    pytest.importorskip("flagquantum.compiler._native_compiler")
    device = DirectedCouplingMap(3, ((0, 1), (1, 2)))
    basis = ("sx", "x", "rz", "cx")
    source = CircuitIR(
        3,
        (
            Instruction("x", (0,)),
            measurement_instruction(0, classical_bit=2),
            conditional_instruction("x", 1, classical_bit=2),
        ),
        dtype="complex128",
    )

    def add_feedback(program: CircuitIR) -> CircuitIR:
        if (
            "native_topology_compilation" not in program.metadata
            or program.metadata.get("feedback_added")
        ):
            return program
        assert any("routing_branch_anchor" in op.metadata for op in program)
        return replace(
            program,
            instructions=(
                *program.instructions,
                conditional_instruction("cx", (0, 2), classical_bit=2),
            ),
            metadata={**program.metadata, "feedback_added": True},
        )

    compiled = compile_native_target(
        source,
        {"coupling_map": device, "basis_gates": basis},
        (2, 1, 0),
        passes={"example.add_feedback": add_feedback},
        optimization_level=optimization_level,
    )

    assert all(op.name in (*basis, "measure") for op in compiled)
    assert all(device.has_edge(*op.wires) for op in compiled if len(op.wires) == 2)
    expected = replace(
        source,
        instructions=(
            *source.instructions,
            conditional_instruction("cx", (0, 2), classical_bit=2),
        ),
    )
    actual_readout = fq.run(CircuitIR.from_json(compiled.to_json()), shots=8)
    expected_readout = fq.run(expected, shots=8)
    assert torch.equal(actual_readout.samples, expected_readout.samples)
    assert torch.equal(
        actual_readout.measurements[1].value, expected_readout.measurements[1].value
    )


def test_native_level_one_cancels_adjacent_gates_and_leading_reset() -> None:
    from flagquantum.compiler.construction.dynamic import reset_instruction

    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = CircuitIR(
        1,
        (
            Instruction("x", (0,)),
            Instruction("x", (0,)),
            reset_instruction(0),
            Instruction("h", (0,)),
        ),
    )

    untouched = _compile_targetless(source, optimization_level=0)
    optimized = _compile_targetless(source, optimization_level=1)

    assert untouched.instructions == source.instructions
    assert tuple(op.name for op in optimized) == ("h",)
    assert optimized.metadata["optimization"] == {"level": 1}


@pytest.mark.parametrize("gate", [Instruction("cz", (0, 1)), Instruction("z", (0,))])
def test_native_level_one_keeps_diagonal_gates_before_readout(
    gate: Instruction,
) -> None:
    from flagquantum.compiler.construction.dynamic import measurement_instruction

    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = CircuitIR(
        2,
        (
            gate,
            measurement_instruction(0, classical_bit=0),
            measurement_instruction(1, classical_bit=1),
        ),
    )

    adjacent = _compile_targetless(source, optimization_level=1)
    full = _compile_targetless(source, optimization_level=2)

    assert sorted(op.name for op in adjacent) == sorted(
        [gate.name, "measure", "measure"]
    )
    assert tuple(op.name for op in full) == ("measure", "measure")
    assert fq.run(adjacent, shots=8).samples.tolist() == [[0, 0]] * 8


@pytest.mark.parametrize("middle", ["diagonal", "cancelling"])
def test_targetless_rechecks_diagonal_gates_after_rewrites(middle: str) -> None:
    from flagquantum.compiler.construction.dynamic import measurement_instruction

    pytest.importorskip("flagquantum.compiler._native_compiler")
    gates = (
        (Instruction("z", (0,)),)
        if middle == "diagonal"
        else (Instruction("x", (0,)), Instruction("x", (0,)))
    )
    source = CircuitIR(
        2,
        (
            Instruction("cz", (0, 1)),
            *gates,
            measurement_instruction(0, classical_bit=0),
            measurement_instruction(1, classical_bit=1),
        ),
    )
    compiled = _compile_targetless(source, optimization_level=2)
    assert compiled.instructions == source.instructions[-2:]


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("right", [0.6, -0.3, -0.29999999])
def test_native_merges_bound_rotations_without_euler_resynthesis(
    level: int, right: float
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = fq.Circuit(2, dtype=torch.complex128).rx(0, 0.3).h(1).rx(0, right).to_ir()
    compiled = _compile_targetless(source, optimization_level=level)
    rotations = tuple(op for op in compiled if op.wires == (0,))
    expected_angle = 0.3 + right
    if expected_angle == 0.0:
        assert not rotations
    else:
        (rotation,) = rotations
        assert rotation.name == "rx"
        assert rotation.params["theta"] == expected_angle
    torch.testing.assert_close(
        fq.run(compiled).statevector(), fq.run(source).statevector(), atol=1e-14, rtol=0
    )


def test_native_level_one_preserves_rotations_separated_by_entanglers() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = (
        fq.Circuit(2, dtype=torch.complex128).rz(0, 0.3).cz(0, 1).rz(0, 0.4).to_ir()
    )

    adjacent = _compile_targetless(source, optimization_level=1)
    full = _compile_targetless(source, optimization_level=2)

    assert tuple(op.name for op in adjacent) == ("rz", "cz", "rz")
    assert len(full.instructions) == 2
    preparation = (Instruction("h", (0,)), Instruction("x", (1,)))
    actual = fq.run(replace(adjacent, instructions=preparation + adjacent.instructions))
    expected = fq.run(replace(source, instructions=preparation + source.instructions))
    torch.testing.assert_close(
        actual.statevector(), expected.statevector(), atol=1e-9, rtol=1e-9
    )


def test_native_level_one_keeps_phase_after_last_reset_is_removed() -> None:
    from flagquantum.compiler.construction.dynamic import reset_instruction

    pytest.importorskip("flagquantum.compiler._native_compiler")
    unitary = fq.Circuit(2, dtype=torch.complex128).h(0).x(1).z(1).x(1).z(1).to_ir()
    source = replace(
        unitary, instructions=(reset_instruction(0), *unitary.instructions)
    )

    compiled = _compile_targetless(source, optimization_level=1)

    assert all(op.name != "reset" for op in compiled)
    torch.testing.assert_close(
        fq.run(compiled).statevector(),
        fq.run(unitary).statevector(),
        atol=1e-9,
        rtol=1e-9,
    )


@pytest.mark.parametrize(("level", "count"), [(0, 4), (1, 2)])
def test_native_custom_passes_use_the_requested_level(level: int, count: int) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = fq.Circuit(2).h(1).z(0).to_ir()

    def add_pair_once(program: CircuitIR) -> CircuitIR:
        if program.metadata.get("pair_added"):
            return program
        pair = (Instruction("x", (0,)),) * 2
        return replace(
            program,
            instructions=(*program.instructions, *pair),
            metadata={**program.metadata, "pair_added": True},
        )

    compiled = _compile_targetless(
        source, optimization_level=level, passes={"example.add_pair": add_pair_once}
    )
    assert compiled.metadata["optimization"] == {"level": level}
    assert compiled.metadata["admitted_passes"] == ["example.add_pair"]
    assert len(compiled.instructions) == count


def test_device_level_one_keeps_a_legal_trivial_layout() -> None:
    from flagquantum.compiler._native_target import compile_native_target
    from flagquantum.compiler.topology.coupling import CouplingMap
    from flagquantum.compiler.topology.link_error_rates import LinkErrorRates

    pytest.importorskip("flagquantum.compiler._native_compiler")
    coupling = CouplingMap.line(4)
    calibration = LinkErrorRates(coupling, {(0, 1): 0.25, (1, 2): 0.25, (2, 3): 0.002})
    target = {"coupling_map": calibration, "basis_gates": ("rx", "rz", "cz")}
    source = fq.Circuit(2, dtype=torch.complex128).h(0).cz(0, 1).to_ir()

    level_one = compile_native_target(source, target, None, optimization_level=1)
    level_two = compile_native_target(source, target, None, optimization_level=2)

    first = level_one.metadata["native_topology_compilation"]
    second = level_two.metadata["native_topology_compilation"]
    assert first["routed_initial_layout"] == (0, 1)
    assert set(second["routed_initial_layout"]) == {2, 3}
    assert first["workspace_qubits"] == (2, 3)
    assert level_one.metadata["optimization"] == {"level": 1}
    torch.testing.assert_close(
        fq.run(level_one).statevector(),
        fq.run(level_two).statevector(),
        atol=1e-9,
        rtol=1e-9,
    )


@pytest.mark.parametrize("optimization_level", [0, 1])
def test_device_compilation_routes_interactions_inside_feedback_blocks(
    optimization_level: int,
) -> None:
    from flagquantum.compiler._native_target import compile_native_target
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )
    from flagquantum.compiler.topology.coupling import CouplingMap

    pytest.importorskip("flagquantum.compiler._native_compiler")
    coupling = CouplingMap.line(3)
    source = CircuitIR(
        3,
        (
            Instruction("x", (0,)),
            measurement_instruction(0, classical_bit=2),
            conditional_instruction("cx", (0, 2), classical_bit=2),
        ),
        dtype="complex128",
    )

    compiled = compile_native_target(
        source,
        {"coupling_map": coupling, "basis_gates": ("rx", "rz", "cz")},
        None,
        optimization_level=optimization_level,
    )
    layout = compiled.metadata["native_topology_compilation"]["routed_initial_layout"]
    if optimization_level == 0:
        assert layout == (0, 1, 2)
    else:
        assert layout != (0, 1, 2)
        assert coupling.has_edge(layout[0], layout[2])
    assert all(coupling.has_edge(*op.wires) for op in compiled if len(op.wires) == 2)
    assert fq.run(compiled, shots=8).samples.tolist() == [[1, 0, 1]] * 8


def test_device_level_zero_routes_without_cancelling_adjacent_gates() -> None:
    from flagquantum.compiler._native_target import compile_native_target
    from flagquantum.compiler.topology.directed_topology import DirectedCouplingMap

    pytest.importorskip("flagquantum.compiler._native_compiler")
    device = DirectedCouplingMap(3, ((0, 1), (1, 2)))
    basis = ("sx", "x", "rz", "cx")
    source = fq.Circuit(3, dtype=torch.complex128).x(1).x(1).h(0).cx(0, 2).to_ir()

    compiled = compile_native_target(
        source,
        {"coupling_map": device, "basis_gates": basis},
        None,
        optimization_level=0,
    )
    metadata = compiled.metadata["native_topology_compilation"]
    native = compiled.instructions[: metadata["native_operation_count"]]
    assert metadata["routed_initial_layout"] == (0, 1, 2)
    assert compiled.metadata["optimization"] == {"level": 0}
    assert sum(op.name == "x" and op.wires == (1,) for op in native) == 2
    assert all(op.name in basis for op in native)
    assert all(device.has_edge(*op.wires) for op in native if len(op.wires) == 2)
    torch.testing.assert_close(
        fq.run(compiled).statevector(),
        fq.run(source).statevector(),
        atol=1e-9,
        rtol=1e-9,
    )


@pytest.mark.parametrize("placed", [False, True])
@pytest.mark.parametrize("level", [1, 2])
def test_guarded_measurement_rechecks_feedback_after_overwriting_its_guard(
    placed: bool, level: int
) -> None:
    from flagquantum.compiler._native_target import compile_native_target
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )
    from flagquantum.compiler.topology.coupling import CouplingMap

    pytest.importorskip("flagquantum.compiler._native_compiler")
    guard = {"is_dynamic": True, "guarded_effect": True, "conditions": ((2, 1),)}
    source = CircuitIR(
        3,
        (
            Instruction("h", (0,)),
            Instruction("x", (2,)),
            measurement_instruction(0, classical_bit=2),
            Instruction("measure", (1,), metadata={**guard, "classical_bit": 2}),
            conditional_instruction("x", 1, classical_bit=2),
            Instruction("reset", (2,), metadata={**guard, "conditions": ((2, 0),)}),
        ),
        dtype="complex128",
    )
    if placed:
        compiled = compile_native_target(
            source,
            {"coupling_map": CouplingMap.line(3), "basis_gates": ("rx", "rz", "cz")},
            (2, 0, 1),
            optimization_level=level,
        )
    else:
        compiled = _compile_targetless(source, optimization_level=level)
    assert {op.name for op in compiled if op.metadata.get("guarded_effect")} == {
        "measure",
        "reset",
    }
    options = fq.ExecutionOptions(seed=19)
    expected = fq.run(source, shots=64, options=options)
    actual = fq.run(compiled, shots=64, options=options)
    assert set(map(tuple, expected.samples.tolist())) == {(0, 0, 0), (1, 0, 0)}
    assert torch.equal(actual.samples, expected.samples)
    assert torch.equal(actual.measurements[1].value, expected.measurements[1].value)


@pytest.mark.parametrize("feedback", [False, True])
def test_native_compiler_preserves_measurement_marker(feedback: bool) -> None:
    from flagquantum.compiler.construction.dynamic import measurement_instruction

    pytest.importorskip("flagquantum.compiler._native_compiler")
    marker = Instruction("measure", (0,), metadata={"is_dynamic": True})
    readout = (measurement_instruction(1, classical_bit=3),) if feedback else ()
    source = CircuitIR(
        2,
        (
            Instruction("x", (0,)),
            Instruction("x", (0,)),
            Instruction("h", (0,)),
            marker,
            Instruction("h", (0,)),
            *readout,
        ),
    )
    compiled = _compile_targetless(source)
    assert tuple(op.name for op in compiled) == ("h", "measure", "h") + (
        ("measure",) if feedback else ()
    )
    assert compiled.instructions[1] is marker


def test_native_feedback_rejects_read_from_marker_without_destination() -> None:
    from flagquantum.compiler.construction.dynamic import conditional_instruction
    from flagquantum.errors import ValidationError

    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = CircuitIR(
        2,
        (
            Instruction("measure", (0,), metadata={"is_dynamic": True}),
            conditional_instruction("x", 1, classical_bit=0),
        ),
    )
    with pytest.raises(
        ValidationError, match="classical bit 0 was read before measurement"
    ):
        _compile_targetless(source)


@pytest.mark.parametrize("level", [1, 2])
def test_targetless_preserves_extra_parameters_on_a_registered_gate(level: int) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    gate = Instruction("t", (0,), params={"theta": 0.0})
    source = CircuitIR(
        1,
        (Instruction("h", (0,)), gate, Instruction("x", (0,)), Instruction("x", (0,))),
        dtype="complex128",
    )
    compiled = _compile_targetless(source, optimization_level=level)
    assert [op.name for op in compiled] == ["h", "t"]
    assert compiled.instructions[1] is gate
    torch.testing.assert_close(
        fq.run(compiled).statevector(), fq.run(source).statevector()
    )


@pytest.mark.parametrize("level", [1, 2])
def test_static_targetless_keeps_independent_source_order(level: int) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    first = Instruction("h", (2,))
    second = Instruction("x", (0,))
    noop = Instruction("i", (1,))
    source = CircuitIR(3, (first, noop, second))
    compiled = _compile_targetless(source, optimization_level=level)
    assert compiled.instructions == (first, second)


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("trainable", [False, True])
def test_static_targetless_merged_rotation_keeps_source_order(
    level: int, trainable: bool
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    theta = torch.tensor(0.1, requires_grad=True) if trainable else 0.1
    phi = torch.tensor(0.2, requires_grad=True) if trainable else 0.2
    source = CircuitIR(
        2,
        (
            Instruction("rx", (0,), params={"theta": theta}),
            Instruction("h", (1,)),
            Instruction("rx", (0,), params={"theta": phi}),
        ),
    )
    compiled = _compile_targetless(source, optimization_level=level)
    assert [op.name for op in compiled] == ["rx", "h"]
    merged = compiled.instructions[0].params["theta"]
    if trainable:
        merged.backward()
        assert theta.grad == pytest.approx(1.0)
        assert phi.grad == pytest.approx(1.0)
    else:
        assert merged == pytest.approx(0.3)


@pytest.mark.parametrize("pair", [("csx", "csxdg"), ("iswap", "iswapdg")])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("level", [1, 2])
def test_native_cancels_source_adjoints_across_disjoint_wires(
    pair: tuple[str, str], reverse: bool, level: int
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    first, second = reversed(pair) if reverse else pair
    survivor = Instruction("h", (1,))
    source = CircuitIR(
        3, (Instruction(first, (2, 0)), survivor, Instruction(second, (2, 0)))
    )
    compiled = _compile_targetless(source, optimization_level=level)
    assert [(op.name, op.wires) for op in compiled] == [("h", (1,))]


def test_native_does_not_cancel_controlled_adjoints_with_reversed_operands() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = CircuitIR(
        2,
        (Instruction("csx", (1, 0)), Instruction("csxdg", (0, 1))),
        dtype="complex128",
    )
    compiled = _compile_targetless(source, optimization_level=1)
    prepare = (Instruction("x", (1,)),)
    expected = fq.run(
        fq.Circuit.from_ir(replace(source, instructions=prepare + source.instructions))
    ).statevector()
    actual = fq.run(
        fq.Circuit.from_ir(
            replace(compiled, instructions=prepare + compiled.instructions)
        )
    ).statevector()
    probe = torch.tensor([0, 1, 0, 0], dtype=torch.complex128)
    assert not torch.allclose(expected, probe)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)


def test_native_unmatched_inverse_becomes_an_opaque_unitary() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    inverse = Instruction("csxdg", (2, 0))
    source = CircuitIR(3, (inverse,), dtype="complex128")

    optimized = _compile_targetless(source, optimization_level=1)

    (opaque,) = optimized
    assert opaque.name == "unitary"
    assert opaque.wires == inverse.wires
    assert opaque.matrix is not None
    assert not any(key.startswith("order:") for key in opaque.metadata)
    restored = CircuitIR.from_json(optimized.to_json())
    torch.testing.assert_close(
        fq.run(restored).statevector(),
        fq.run(source).statevector(),
        atol=1e-12,
        rtol=0,
    )


def test_native_unmatched_inverses_preserve_an_opaque_custom_matrix() -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    matrix = torch.tensor(
        [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]],
        dtype=torch.complex128,
    )
    opaque = Instruction("unitary", (1, 0), matrix=matrix)
    source = CircuitIR(
        2,
        (Instruction("iswap", (1, 0)), opaque, Instruction("iswapdg", (1, 0))),
        dtype="complex128",
    )

    optimized = _compile_targetless(source, optimization_level=1)

    assert optimized.instructions[1].matrix is not None
    torch.testing.assert_close(optimized.instructions[1].matrix, opaque.matrix)
    restored = CircuitIR.from_json(optimized.to_json())
    torch.testing.assert_close(
        fq.run(restored).statevector(),
        fq.run(source).statevector(),
        atol=1e-12,
        rtol=0,
    )


def test_native_cancels_conditioned_adjoints_without_changing_readout() -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )

    pytest.importorskip("flagquantum.compiler._native_compiler")
    source = CircuitIR(
        3,
        (
            Instruction("h", (0,)),
            Instruction("h", (2,)),
            measurement_instruction(0, classical_bit=0),
            conditional_instruction("csx", (2, 1), classical_bit=0),
            Instruction("x", (0,)),
            conditional_instruction("csxdg", (2, 1), classical_bit=0),
            measurement_instruction(2, classical_bit=2),
        ),
        dtype="complex128",
    )

    optimized = _compile_targetless(source, optimization_level=1)

    assert not any(op.name in {"csx", "csxdg"} for op in optimized)
    options = fq.ExecutionOptions(seed=19)
    expected = fq.run(source, shots=64, options=options)
    actual = fq.run(optimized, shots=64, options=options)
    torch.testing.assert_close(actual.samples, expected.samples, atol=0, rtol=0)
    torch.testing.assert_close(
        actual.measurements[1].value,
        expected.measurements[1].value,
        atol=0,
        rtol=0,
    )
