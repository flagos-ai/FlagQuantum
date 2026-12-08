"""User-facing compiler selection stays explicit and fail-closed."""

import pytest

import flagquantum as fq
from flagquantum.compute.remote import DeploymentResult, ProviderTaskHandle

pytestmark = pytest.mark.unit


def test_fq_compile_uses_builtin_compiler_by_default():
    source = fq.Circuit(2).h(0).cx(0, 1)

    compiled = fq.compile(source)

    assert isinstance(compiled, fq.CircuitIR)
    assert compiled.n_wires == 2


@pytest.mark.parametrize("physical_width", (3, 4))
def test_fq_compile_offline_directed_target_preserves_an_asymmetric_state(
    physical_width: int,
) -> None:
    import torch

    from flagquantum.compiler.topology.directed_topology import DirectedCouplingMap

    pytest.importorskip("flagquantum.compiler._upstream_compiler")
    topology = DirectedCouplingMap(
        physical_width, ((wire, wire - 1) for wire in range(1, physical_width))
    )
    basis = ("rz", "sx", "x", "cx")
    source = fq.Circuit(3, dtype=torch.complex128).h(0).cx(0, 2).s(1).x(2)
    state = torch.tensor([1, 0, 2j, 0, 0, 3 + 4j, 0, 0], dtype=torch.complex128)
    state /= torch.linalg.vector_norm(state)

    layout = (physical_width - 1, 1, 0)
    compiled = fq.compile(
        source,
        target={"coupling_map": topology, "basis_gates": basis},
        target_qubits=layout,
    )

    info = compiled.metadata["native_topology_compilation"]
    assert info["routed_initial_layout"] == layout
    assert info["workspace_qubits"] == tuple(range(3, physical_width))
    word = compiled.instructions[: info["native_operation_count"]]
    assert all(inst.name in basis for inst in word)
    assert all(topology.has_edge(*inst.wires) for inst in word if len(inst.wires) == 2)
    expected = fq.run(source, initial_state=state).statevector()
    stride = 2 ** (physical_width - 3)
    embedded = torch.zeros(2**physical_width, dtype=state.dtype)
    embedded[::stride] = state
    actual = fq.run(fq.Circuit.from_ir(compiled), initial_state=embedded).statevector()
    expected_state = torch.zeros_like(embedded)
    expected_state[::stride] = expected.reshape(-1)
    torch.testing.assert_close(actual.reshape(-1), expected_state, rtol=1e-9, atol=1e-9)


def test_fq_compile_offline_target_preserves_measurement_and_feedforward() -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
        reset_instruction,
    )
    from flagquantum.compiler.topology.coupling import CouplingMap
    from flagquantum.core.ir.circuit import Instruction

    pytest.importorskip("flagquantum.compiler._upstream_compiler")
    topology = CouplingMap(3, ((0, 1), (1, 2)))
    source = fq.CircuitIR(
        3,
        (
            Instruction("x", (0,)),
            measurement_instruction(0, classical_bit=2),
            conditional_instruction("x", (2,), conditions={2: 1}),
            Instruction("cx", (2, 0)),
            reset_instruction(2),
            conditional_instruction("x", (1,), conditions={2: 1}),
        ),
    )

    compiled = fq.compile(
        source,
        target={"coupling_map": topology, "basis_gates": ("rx", "rz", "cz")},
        target_qubits=(2, 1, 0),
    )

    assert compiled.metadata["native_topology_compilation"][
        "routed_initial_layout"
    ] == (
        2,
        1,
        0,
    )
    assert all(
        topology.has_edge(*inst.wires)
        for inst in compiled.instructions
        if len(inst.wires) == 2
    )
    expected = fq.run(source, shots=8)
    actual = fq.run(compiled, shots=8)
    assert len(actual.measurements) == len(expected.measurements) == 2
    assert (
        actual.measurements[0].value.tolist() == expected.measurements[0].value.tolist()
    )
    assert (
        actual.measurements[1].value.tolist() == expected.measurements[1].value.tolist()
    )


def test_fq_compile_resolves_quafu_target_for_named_plugin(monkeypatch):
    source = fq.Circuit(2).h(0).cx(0, 1)
    chip_info = {
        "calibration_time": "2026-09-09 12:00:00",
        "qubits_info": {"Q3": {}, "Q4": {}},
        "couplers_info": {"C0": {"qubits_index": [3, 4], "fidelity": 0.99}},
    }
    captured = {}

    class Provider:
        def _qsteed_chip_info(self, backend):
            assert backend == "ScQ-P10"
            return chip_info

    def compile_with_extension(program, *, extension, target):
        captured.update(extension=extension, target=target)
        return program

    monkeypatch.setattr("flagquantum.compute.remote.QuafuProvider", Provider)
    monkeypatch.setattr(
        "flagquantum.ecosystem.extensions.compile_with_extension",
        compile_with_extension,
    )

    compiled = fq.compile(source, compiler="qsteed", target="quafu:ScQ-P10")

    assert compiled == source.to_ir()
    assert captured == {
        "extension": "qsteed",
        "target": {
            "provider": "quafu",
            "backend": "ScQ-P10",
            "chip_info": chip_info,
        },
    }

    fq.compile(
        source,
        compiler="qsteed",
        target="quafu:ScQ-P10",
        target_qubits=(4, 3),
    )
    assert captured["target"]["target_qubits"] == (4, 3)


def test_fq_run_compiles_packages_and_executes_one_remote_target(monkeypatch):
    circuit = fq.Circuit(2).h(0).cx(0, 1)
    compiled = circuit.to_ir()
    captured = {}

    class Provider:
        pass

    def compile_target(program, *, compiler, target, target_qubits=None):
        captured.update(
            program=program,
            compiler=compiler,
            target=target,
            target_qubits=target_qubits,
        )
        return compiled

    def deploy_target(program, provider, *, shots, name=None):
        captured.update(compiled=program, provider=provider, shots=shots, name=name)
        handle = ProviderTaskHandle("quafu", "task-17", "ScQ-P10")
        return DeploymentResult(
            handle=handle,
            counts={"00": 513, "11": 511},
            shots=1024,
            metadata={"deployment_artifact_sha256": "artifact-17"},
        )

    monkeypatch.setattr("flagquantum._api.compile", compile_target)
    monkeypatch.setattr(
        "flagquantum.compute.remote.qpu.execution.QuafuProvider", Provider
    )
    monkeypatch.setattr(
        "flagquantum.compute.remote.qpu.execution.deploy_circuit", deploy_target
    )

    result = fq.run(
        circuit,
        compiler="qsteed",
        target="quafu:ScQ-P10",
        shots=1024,
    )

    assert isinstance(result, fq.ExecutionResult)
    assert result.measurement("counts").value == [{"00": 513, "11": 511}]
    assert result.provenance["task_id"] == "task-17"
    assert result.native().handle.task_id == "task-17"
    assert captured == {
        "program": circuit,
        "compiler": "qsteed",
        "target": "quafu:ScQ-P10",
        "target_qubits": None,
        "compiled": compiled,
        "provider": captured["provider"],
        "shots": 1024,
        "name": None,
    }
    assert isinstance(captured["provider"], Provider)

    fq.run(
        circuit,
        compiler="qsteed",
        target="quafu:ScQ-P10",
        shots=1024,
        name="  bell calibration  ",
        target_qubits=(4, 3),
    )
    assert captured["name"] == "bell calibration"
    assert captured["target_qubits"] == (4, 3)


def test_fq_run_remote_controls_fail_closed_when_incomplete():
    circuit = fq.Circuit(1).x(0)

    with pytest.raises(ValueError, match="requires a compiler target"):
        fq.compile(circuit, compiler="qsteed", target_qubits=(0,))
    with pytest.raises(TypeError, match="both compiler and target"):
        fq.run(circuit, compiler="qsteed", shots=1024)
    with pytest.raises(ValueError, match="positive integer"):
        fq.run(
            circuit,
            compiler="qsteed",
            target="quafu:ScQ-P10",
            shots=0,
        )
    with pytest.raises(ValueError, match="non-empty string"):
        fq.run(
            circuit,
            compiler="qsteed",
            target="quafu:ScQ-P10",
            shots=1024,
            name="  ",
        )


def test_fq_run_uses_resident_jiuding_workspace(monkeypatch):
    circuit = fq.Circuit(2).h(0).cx(0, 1)
    expected = object()
    captured = {}

    def run(program, *, target, outputs=None, shots=None, **controls):
        assert controls == {
            "options": None,
            "noise_model": None,
            "compiler": None,
            "target_qubits": None,
            "name": None,
        }
        captured.update(program=program, target=target, outputs=outputs, shots=shots)
        return expected

    monkeypatch.setattr(
        "flagquantum.compute.remote.compute.execution.execute_jiuding", run
    )

    output = fq.expectation(fq.Z(0))
    result = fq.run(circuit, target="jiuding:gpu", outputs=output)

    assert result is expected
    assert captured == {
        "program": circuit,
        "target": "jiuding:gpu",
        "outputs": output,
        "shots": None,
    }


def test_fq_run_passes_jiuding_sampling_controls(monkeypatch):
    expected = object()
    captured = {}

    def run(program, *, target, outputs=None, shots=None, **controls):
        assert controls == {
            "options": None,
            "noise_model": None,
            "compiler": None,
            "target_qubits": None,
            "name": None,
        }
        captured.update(target=target, outputs=outputs, shots=shots)
        return expected

    monkeypatch.setattr(
        "flagquantum.compute.remote.compute.execution.execute_jiuding", run
    )
    output = fq.counts()

    result = fq.run(
        fq.Circuit(2).h(0).cx(0, 1),
        target="jiuding:gpu",
        outputs=output,
        shots=1024,
    )

    assert result is expected
    assert captured == {
        "target": "jiuding:gpu",
        "outputs": output,
        "shots": 1024,
    }


@pytest.mark.parametrize(
    ("keyword", "value", "message"),
    [
        ("compiler", "flagquantum", "does not accept compiler"),
        ("target_qubits", (0,), "does not accept target_qubits"),
        ("name", "bell", "does not accept name"),
        ("options", object(), "options and noise_model"),
        ("noise_model", object(), "options and noise_model"),
    ],
)
def test_fq_run_jiuding_rejects_unsupported_controls(keyword, value, message):
    with pytest.raises(TypeError, match=message):
        fq.run(fq.Circuit(1), target="jiuding:gpu", **{keyword: value})


def test_fq_run_jiuding_rejects_local_execution_plan():
    plan = fq.plan(fq.Circuit(1))

    with pytest.raises(TypeError, match="not an ExecutionPlan"):
        fq.run(plan, target="jiuding:cpu")


def test_fq_compile_reuses_only_the_matching_link_calibration() -> None:
    import torch

    from flagquantum.compiler.topology.coupling import CouplingMap
    from flagquantum.compiler.topology.link_error_rates import LinkErrorRates

    pytest.importorskip("flagquantum.compiler._upstream_compiler")
    topology = CouplingMap(4, ((0, 1), (1, 2), (2, 3)))
    source = fq.Circuit(2, dtype=torch.complex128).x(0).cx(0, 1)
    left = LinkErrorRates(topology, {(0, 1): 0.01, (1, 2): 0.2, (2, 3): 0.08})
    right = LinkErrorRates(topology, {(0, 1): 0.08, (1, 2): 0.2, (2, 3): 0.01})

    for calibration, expected in ((left, {0, 1}), (right, {2, 3}), (left, {0, 1})):
        compiled = fq.compile(
            source,
            target={"coupling_map": calibration, "basis_gates": ("rx", "rz", "cz")},
        )
        layout = compiled.metadata["native_topology_compilation"][
            "routed_initial_layout"
        ]
        assert set(layout) == expected
        result = fq.run(compiled).statevector()
        expected_state = torch.zeros_like(result)
        expected_state[0, 12] = 1
        torch.testing.assert_close(result, expected_state, atol=1e-9, rtol=1e-9)
