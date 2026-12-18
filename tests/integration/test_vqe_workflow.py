"""Exercise the local workflow without credentials or remote submission."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.compiler import CouplingMap
from flagquantum.compute.remote.package import CloudBackendProfile
from flagquantum.runtime.workflow import Workflow, verify_compiled_vqe

pytestmark = pytest.mark.integration


def test_training_uses_parameter_names_and_preserves_the_template() -> None:
    template = fq.Circuit(2).ry(0, fq.Parameter("a")).rx(1, fq.Parameter("b"))
    workflow = Workflow(template, fq.Z(0) @ fq.Z(1))
    initial = {"b": 0.4, "a": 0.2}
    result = workflow.run(initial=initial, steps=3, methods=["mps"], shots=37)
    assert result.training is not None
    assert result.training.n_steps == 3
    assert result.energy < result.training.history[0]
    assert 1 - 1e-6 <= result.fidelity <= 1
    assert tuple(result.verification) == ("mps",)
    assert result.verification["mps"].plan.method == "mps"
    assert result.package.shots == 37
    assert result.prediction is None
    assert template.is_parameterized()
    again = workflow.run(initial={"a": 0.2, "b": 0.4}, steps=3, methods=["statevector"])
    assert again.training is not None
    torch.testing.assert_close(result.training.parameters, again.training.parameters)


def test_routed_circuit_and_global_phase() -> None:
    backend = CloudBackendProfile(
        provider="local", name="line", n_qubits=3, coupling_map=CouplingMap.line(3)
    )
    circuit = fq.Circuit(3).h(0).cx(0, 2)
    observable = fq.Z(0) @ fq.Z(2)
    result = Workflow(circuit, observable).run(backend=backend)
    assert result.training is None
    assert result.energy == pytest.approx(1, abs=1e-6)
    assert len(result.package.ir.instructions) > len(circuit.to_ir().instructions)
    flipped = fq.Circuit(3).rx(0, theta=2 * torch.pi).h(0).cx(0, 2)
    _, fidelity, _ = verify_compiled_vqe(
        flipped, result.package, observable, methods=["mps"]
    )
    assert fidelity == pytest.approx(1, abs=1e-6)


def test_prediction_uses_compiled_gates_and_a_matching_snapshot() -> None:
    chip = {
        "calibration_time": "2026-08-14 10:30:00",
        "basis_gates": ["h", "rx", "ry", "rz", "cz"],
        "qubits_info": {
            key: {"T1": 40.0, "T2": 60.0, "fidelity": 1.0, "length": 6.4e-8}
            for key in ("Q0", "Q1")
        },
        "couplers_info": {
            "C0": {"qubits_index": [0, 1], "fidelity": 1.0, "length": 2.24e-7}
        },
    }
    twin = fq.twin.from_quafu_chip_info(chip, target="quafu:fixture", qubits=(0, 1))
    backend = CloudBackendProfile(provider="quafu", name="fixture", n_qubits=2)
    source = fq.Circuit(2).x(1).x(1).h(0).cx(0, 1)
    workflow = Workflow(source, fq.Z(0) @ fq.Z(1))
    result = workflow.run(backend=backend, twin=twin)
    assert len(result.package.ir.instructions) < len(source.to_ir().instructions)
    assert result.prediction == twin.predict(fq.Circuit.from_ir(result.package.ir))
    assert result.prediction is not None
    assert result.prediction.total_variation_from_ideal > 0
    with pytest.raises(ValueError, match="provider and backend"):
        workflow.run(twin=twin)
    other = replace(twin, snapshot=replace(twin.snapshot, physical_qubits=(1, 0)))
    with pytest.raises(ValueError, match="identity physical"):
        workflow.run(backend=backend, twin=other)


@pytest.mark.parametrize("methods", [[], ["mps", "mps"], ["auto"], ["invalid"]])
def test_invalid_replay_requests_are_refused(methods: list[str]) -> None:
    with pytest.raises(ValueError, match="distinct replay methods"):
        Workflow(fq.Circuit(1), fq.Z(0)).run(methods=methods)


def test_unsupported_inputs_fail_before_training() -> None:
    workflow = Workflow(fq.Circuit(1).ry(0, fq.Parameter("angle")), fq.Z(0))
    with pytest.raises(ValueError, match="exactly"):
        workflow.run(initial={"wrong": 0.2})
    with pytest.raises(ValueError, match="finite"):
        workflow.run(initial={"angle": float("nan")})
    with pytest.raises(ValueError, match="positive steps"):
        workflow.run(initial={"angle": 0.2}, steps=0)
    with pytest.raises(ValueError, match="initial state"):
        Workflow(fq.Circuit(1, inputs=torch.tensor([0.0, 1.0])), fq.Z(0)).run()
    with pytest.raises(ValueError, match="at most"):
        Workflow(fq.Circuit(11), fq.Z(0)).run()


def test_preflight_refuses_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.runtime import workflow

    execute = workflow.run

    def fallback(*args, **kwargs):
        result = execute(*args, **kwargs)
        if result.runtime["mode"] == "mps":
            return replace(result, compatibility={"fallback_used": True})
        return result

    monkeypatch.setattr(workflow, "run", fallback)
    with pytest.raises(ValueError, match="Requested mps"):
        Workflow(fq.Circuit(2).h(0), fq.Z(0)).run(methods=["mps"])


def test_tampered_export_fails_before_replay() -> None:
    circuit = fq.Circuit(2).h(0).cx(0, 1)
    observable = fq.Z(0) @ fq.Z(1)
    package = Workflow(circuit, observable).run(methods=["statevector"]).package
    changed = replace(package, qasm=package.qasm.replace("h q[0]", "x q[0]"))
    with pytest.raises(ValueError, match="QASM does not match the packaged IR"):
        verify_compiled_vqe(circuit, changed, observable)
