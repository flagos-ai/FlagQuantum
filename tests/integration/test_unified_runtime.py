"""Check independent routing data, calibration consistency and audited results."""

import hashlib
import json
from dataclasses import replace

import pytest
import torch

from examples.training.sharded_twin_routing import training_workflow
from examples.training.unified_runtime import calibration_views
from flagquantum.compiler import CouplingMap
from flagquantum.compute.remote.package import (
    CloudBackendProfile,
    validate_deployment_package,
)
from flagquantum.errors import ValidationError
from flagquantum.runtime import _memory_policy
from flagquantum.runtime.distributed import init_torch_distributed
from flagquantum.runtime.unified import MemoryPlan, UnifiedRuntime, _check_twins

pytestmark = pytest.mark.integration


def request() -> dict:
    first, second = calibration_views(17)
    return dict(
        workflow=training_workflow(),
        initial={"theta": 0.4, "phi": 0.2},
        steps=2,
        backend=CloudBackendProfile(
            provider="quafu",
            name="fixture",
            n_qubits=3,
            coupling_map=CouplingMap.line(3),
        ),
        twin=first,
        memory_twin=second,
        memory=MemoryPlan(distance=3, rounds=2, bond=4, shots=67, pilot_shots=32),
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_offline_report(device: str) -> None:
    pytest.importorskip("stim")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    output = UnifiedRuntime(device).run(**request())
    assert output is not None
    package = validate_deployment_package(output.deployment.package)
    row = json.loads(json.dumps(output.report, allow_nan=False))
    assert row["training"]["parameters"] == dict(
        zip(
            package.metadata["parameter_names"],
            package.metadata["optimized_parameters"],
            strict=True,
        )
    )
    assert (
        row["deployment"]["artifact_sha256"]
        == package.metadata["deployment_artifact_sha256"]
    )
    assert (
        row["deployment"]["qasm_sha256"]
        == hashlib.sha256(package.qasm.encode()).hexdigest()
    )
    assert row["deployment"]["route"] == row["deployment"]["candidates"][0]["strategy"]
    assert row["verification"]["fidelity"] == pytest.approx(1, abs=1e-6)
    assert len(row["verification"]["energies"]) == 4
    memory = row["surface_memory"]
    assert memory["shots"] == 67 and memory["disagreements"] == 0
    assert not memory["approximate"]
    assert memory["selected"] == min(
        memory["pilot_median_seconds"], key=memory["pilot_median_seconds"].get
    )


@pytest.mark.parametrize("winner", ["full", "compressed", "adaptive"])
def test_policy_routes_obey_budget(
    monkeypatch: pytest.MonkeyPatch, winner: str
) -> None:
    pytest.importorskip("stim")

    def timed(decoder, modes, bits, ctx):
        assert ("compressed" in modes) == (winner == "compressed")
        return {key: 1.0 if key == winner else 2.0 for key in modes}

    monkeypatch.setattr(_memory_policy, "_profile", timed)
    plan = MemoryPlan(
        distance=3,
        rounds=3,
        shots=129,
        pilot_shots=32,
        bond=4,
        max_discarded_mass=0.9 if winner == "compressed" else 0.0,
    )
    ctx = init_torch_distributed(device="cpu")
    row = _memory_policy.run_memory(plan, calibration_views(17)[1], ctx)
    assert row["selected"] == winner
    assert row["approximate"] == (winner == "compressed")
    assert row["pilot_seeds"] == [plan.seed] and row["test_seeds"] == [plan.seed + 1]
    assert row["shots"] == 129 and row["discarded_mass"] > 0
    if winner != "compressed":
        assert row["disagreements"] == 0


def test_reject_drift_and_budget_errors() -> None:
    a, b = calibration_views(17)
    with pytest.raises(ValidationError, match="same backend"):
        _check_twins(a, replace(b, snapshot=replace(b.snapshot, backend_name="other")))
    with pytest.raises(ValidationError, match="leading"):
        _check_twins(
            a,
            replace(
                b,
                snapshot=replace(
                    b.snapshot, physical_qubits=tuple(reversed(range(17)))
                ),
            ),
        )
    for plan in (
        MemoryPlan(max_discarded_mass=-1),
        MemoryPlan(max_discarded_mass=float("nan")),
        MemoryPlan(distance=7, rounds=3),
        MemoryPlan(shots=1),
        MemoryPlan(bond=1),
    ):
        with pytest.raises(ValidationError):
            plan.validate(2)


def test_existing_group_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = request()
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    with pytest.raises(ValidationError, match="ownership"):
        UnifiedRuntime().run(**kwargs)


def test_requested_cuda_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = request()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValidationError, match="CUDA"):
        UnifiedRuntime("cuda").run(**kwargs)


def test_session_lifetime() -> None:
    pytest.importorskip("stim")
    with UnifiedRuntime("cpu").session() as runtime:
        with pytest.raises(ValidationError, match="nest"), runtime.session():
            pass
        first = runtime.run(**request())
        second = runtime.run(**request())
        assert first.report["deployment"] == second.report["deployment"]
    with pytest.raises(ValidationError, match="closed"):
        runtime.run(**request())
