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


@pytest.mark.parametrize(
    ("shots", "a", "b", "reason"),
    [
        (64, [20, 21], [9, 10], "one_sparse_block"),
        (1025, [], [], "insufficient_history"),
        (1025, [20], [9, 10], "insufficient_history"),
        (1025, [20, 21], [float("nan"), 10], "insufficient_history"),
        (1025, [20, 21], [19, 20], "insufficient_dual_advantage"),
        (65536, [20, 21, 200], [14, 15, 200], "measured_dual_advantage"),
    ],
)
def test_placement_history(shots, a, b, reason):
    from flagquantum.runtime._placement_policy import DeviceLoad, choose_placement

    devices = [DeviceLoad("a", "H", "1", 8000, 10), DeviceLoad("b", "H", "1", 6000, 1)]
    choice = choose_placement(devices, workspace_mib=256, shots=shots, single=a, dual=b)
    assert choice.reason == reason
    assert choice.devices == (
        ("b", "a") if reason == "measured_dual_advantage" else ("b",)
    )


def test_placement_pressure_and_order():
    from flagquantum.runtime._placement_policy import DeviceLoad, choose_placement

    free = DeviceLoad("a", "H", "1", 8000, 0)
    args = dict(workspace_mib=512, shots=8193, single=[10, 10], dual=[5, 6])
    for other in (
        replace(free, uuid="b", free_mib=2559),
        replace(free, uuid="b", utilization=21),
        replace(free, uuid="b", model="J"),
    ):
        assert choose_placement([free, other], **args).devices == ("a",)
        with pytest.raises(ValidationError, match="requires two"):
            choose_placement([other, free], cards="2", **args)
    with pytest.raises(ValidationError, match="no eligible"):
        choose_placement([replace(free, utilization=100)], **args)
    with pytest.raises(ValidationError, match="duplicated"):
        choose_placement([free, free], **args)


def test_schedule_filters_receipts(tmp_path):
    from examples.training.scheduled_runtime import fingerprint, history

    now = 800000
    profile = dict(workflow=dict(sparse_shots=1234))
    good = dict(
        status="verified",
        profile=profile,
        key=fingerprint(profile),
        finished=now,
        width=1,
        seconds=12,
    )
    for i, overrides in enumerate(
        (
            {},
            dict(seconds=-1),
            dict(width=True),
            dict(finished=1),
            dict(finished=now + 1),
            dict(status="failed"),
            dict(key="b"),
            dict(width=2, seconds=11),
        )
    ):
        p = tmp_path / str(i)
        p.mkdir()
        (p / "receipt.json").write_text(json.dumps(good | overrides))
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "receipt.json").write_text("{")
    assert history(tmp_path, profile, now) == {1234: ([12], [11])}


def test_scheduler_preserves_mask(monkeypatch):
    from examples.training import scheduled_runtime as scheduler

    gpu = "GPU-12345678-1111-2222-3333-123456789abc"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="UUID"):
        scheduler.inventory()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu)
    monkeypatch.setattr(
        scheduler.subprocess,
        "check_output",
        lambda *a, **k: f"{gpu}, H800, 1, 80000, 1",
    )
    assert scheduler.inventory()[0].uuid == gpu
    monkeypatch.setattr(
        scheduler.subprocess,
        "check_output",
        lambda *a, **k: "unexpected, H800, 1, 80000, 1",
    )
    with pytest.raises(ValueError, match="disagrees"):
        scheduler.inventory()


def test_repeat_cli_isolates_reports(monkeypatch, tmp_path, capsys):
    import sys

    from examples.training.unified_runtime import main

    pytest.importorskip("stim")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "example",
            "--device",
            "cpu",
            "--repeat",
            "2",
            "--distance",
            "3",
            "--shots",
            "67",
            "--pilot-shots",
            "32",
            "--output",
            str(tmp_path),
        ],
    )
    main()
    capsys.readouterr()
    for i in ("0", "1"):
        p = tmp_path / i
        report = json.loads((p / "report.json").read_text())
        assert (
            hashlib.sha256((p / "verified.qasm").read_bytes()).hexdigest()
            == report["deployment"]["qasm_sha256"]
        )


def test_scheduler_cold_start_and_failure(monkeypatch, tmp_path):
    import subprocess
    import sys

    from examples.training import scheduled_runtime as scheduler

    for name in ("RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(scheduler, "version", lambda name: "test")
    devices = [
        scheduler.DeviceLoad("busy", "H", "1", 12000, 95),
        scheduler.DeviceLoad("free", "H", "1", 12000, 0),
    ]
    monkeypatch.setattr(scheduler, "inventory", lambda: devices)
    monkeypatch.setattr(
        sys,
        "argv",
        ["scheduler", "--runs", str(tmp_path), "--", "--sparse-distance", "5"],
    )

    def fail(cmd, *, env, check, stdout):
        assert check and env["CUDA_VISIBLE_DEVICES"] == "free"
        assert "torch.distributed.run" not in cmd
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(scheduler.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        scheduler.main()
    assert not list(tmp_path.glob("*/receipt.json"))


def test_scheduler_rejects_unverified_report(tmp_path):
    from examples.training.scheduled_runtime import verify

    report = dict(
        placement=dict(world_size=2, training_and_decoder="cuda:0"),
        training=dict(sharded=True),
        verification=dict(fidelity=1.0),
        deployment=dict(qasm_sha256="invalid"),
        sparse_memory=dict(
            world_size=2, bases=dict(x=dict(shots=128), z=dict(shots=128))
        ),
    )
    (tmp_path / "report.json").write_text(json.dumps(report))
    (tmp_path / "verified.qasm").write_text("test")
    with pytest.raises(ValueError, match="disagrees"):
        verify(tmp_path, 1, 2, 128)


def _model_choice(shots=300, **overrides):
    from flagquantum.runtime._placement_policy import DeviceLoad, choose_placement

    args = dict(
        devices=[DeviceLoad(k, "H", "1", 8000, 0) for k in ("a", "b")],
        workspace_mib=256,
        shots=shots,
        history={
            100: ([4, 6], [7, 9]),
            200: ([8, 12], [8, 10]),
            400: ([18, 22], [12, 14]),
        },
    )
    return choose_placement(**(args | overrides))


def test_prediction_feedback_and_exact_precedence():
    choice = _model_choice()
    assert [a.shots for a in choice.anchors] == [200, 400]
    assert (choice.single_seconds, choice.dual_seconds) == (15, 11)
    assert choice.reason == "predicted_dual_advantage"
    revised = _model_choice(dual=[23])
    assert revised.dual_seconds == 15
    assert revised.reason == "predicted_single_preferred"
    partial = _model_choice(dual=[16, 20])
    assert (partial.single_seconds, partial.dual_seconds) == (15, 18)
    exact = _model_choice(single=[18, 22], dual=[14, 16])
    assert not exact.anchors and exact.reason == "measured_dual_advantage"
    assert (exact.single_seconds, exact.dual_seconds) == (20, 15)
    forced = _model_choice(cards="1")
    assert forced.devices == ("a",) and forced.reason == "explicit_trial"
    assert forced.anchors == choice.anchors


@pytest.mark.parametrize("shots", [1, 64, 99, 100, 400, 401, 65536])
def test_prediction_does_not_extrapolate(shots):
    choice = _model_choice(shots)
    assert not choice.anchors and choice.devices == ("a",)
    assert choice.single_seconds is choice.dual_seconds is None


@pytest.mark.parametrize(
    "upper",
    [
        ([11, 12], [5, 6]),
        ([4, 5], [11, 12]),
        ([13], [14, 15]),
        ([11, 12], [10, float("inf")]),
    ],
)
def test_prediction_rejects_unreliable_bracket(upper):
    choice = _model_choice(history={200: ([10, 10], [10, 10]), 400: upper})
    assert not choice.anchors and choice.reason == "insufficient_history"


def test_predicted_dual_cannot_override_pressure():
    from flagquantum.runtime._placement_policy import DeviceLoad

    free = DeviceLoad("a", "H", "1", 8000, 0)
    choice = _model_choice(devices=[free, replace(free, uuid="b", utilization=90)])
    assert choice.anchors and choice.devices == ("a",)
    assert choice.reason == "no_eligible_pair"


def test_model_history_isolates_profiles_and_uses_recent_samples(tmp_path):
    from examples.training.scheduled_runtime import fingerprint, history

    profile = dict(pool=[["a", "H", "1"]], workflow=dict(sparse_shots=300, repeat=1))

    def write(stamp, other, key=None):
        p = tmp_path / str(stamp)
        p.mkdir()
        row = dict(
            key=key or fingerprint(other),
            profile=other,
            status="verified",
            finished=stamp,
            width=1,
            seconds=stamp,
        )
        (p / "receipt.json").write_text(json.dumps(row))

    low = dict(profile, workflow=dict(sparse_shots=100, repeat=1))
    for i in range(7, 0, -1):
        write(i, low)
    write(8, dict(low, pool=[]))
    write(9, dict(profile, workflow=dict(sparse_shots=100, repeat=2)))
    write(10, dict(low, pool=[]), fingerprint(low))
    write(11, dict(profile, workflow=dict(sparse_shots=None, repeat=1)))
    write(12, dict(profile, workflow=dict(sparse_shots=True, repeat=1)))
    assert history(tmp_path, profile, 13) == {
        100: ([3, 4, 5, 6, 7], []),
        1024: ([11], []),
    }
