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
    assert history(tmp_path, profile, now)[None] == {1234: ([12], [11])}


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
    assert history(tmp_path, profile, 13)[None] == {
        100: ([3, 4, 5, 6, 7], []),
        1024: ([11], []),
    }


def _transfer_case(**overrides):
    from flagquantum.runtime._placement_policy import Workload

    profiles = {
        Workload(7, 5, 128, 256): {100: ([8, 8], [6, 6]), 500: ([16, 16], [10, 10])},
        Workload(11, 3, 256, 512): {300: ([18, 18], [13, 13])},
    }
    args = dict(
        workspace_mib=384,
        workload=Workload(9, 4, 192, 384),
        history={},
        profiles=profiles,
    )
    return _model_choice(**(args | overrides))


def test_nearby_workloads_preserve_evidence_and_feedback():
    result = _transfer_case()
    assert result.reason == "predicted_dual_advantage"
    assert len(result.neighbors) == 2 and not result.anchors
    assert sum(n.weight for n in result.neighbors) == pytest.approx(1)
    assert sorted(len(n.sources) for n in result.neighbors) == [1, 2]
    assert 12 < result.single_seconds < 18
    assert 8 < result.dual_seconds < 13
    assert _transfer_case(single=[20]).single_seconds == pytest.approx(
        (2 * result.single_seconds + 20) / 3
    )
    assert _transfer_case(single=[13, 15]).single_seconds == 14
    assert not _transfer_case(single=[12, 13], dual=[14, 15]).neighbors
    own = _transfer_case(history={100: ([10, 10], [12, 12]), 500: ([14, 14], [15, 15])})
    assert own.anchors and not own.neighbors and own.single_seconds == 12
    assert _transfer_case(cards="1").devices == ("a",)


@pytest.mark.parametrize(
    "coords",
    [
        (5, 4, 192, 384),
        (9, 2, 192, 384),
        (9, 4, 96, 384),
        (9, 4, 192, 600),
        (11, 5, 192, 384),
    ],
)
def test_transfer_does_not_extrapolate(coords):
    from flagquantum.runtime._placement_policy import Workload

    result = _transfer_case(workload=Workload(*coords), workspace_mib=coords[3])
    assert result.reason == "insufficient_history" and not result.neighbors


def test_transfer_rejects_invalid_or_incomplete_evidence():
    from flagquantum.runtime._placement_policy import Workload

    with pytest.raises(ValidationError):
        Workload(9, 4, True, 512)
    with pytest.raises(ValidationError):
        _transfer_case(workspace_mib=512)
    assert not _transfer_case(shots=600).neighbors
    assert not _transfer_case(shots=64).neighbors
    a = Workload(7, 5, 128, 256)
    b = Workload(11, 3, 256, 512)
    sparse = {a: {300: ([8, 8], [6])}, b: {300: ([20, 20], [13, 13])}}
    assert not _transfer_case(profiles=sparse).neighbors


def test_nearby_workload_pool_is_bounded_and_deterministic():
    from flagquantum.runtime._placement_policy import Workload

    profiles = {
        Workload(d, r, b, m): {300: ([14, 14], [10, 10])}
        for d, r, b, m in (
            (7, 4, 192, 384),
            (11, 4, 192, 384),
            (9, 3, 192, 384),
            (9, 5, 192, 384),
            (7, 5, 128, 256),
            (9, 4, 64, 384),
        )
    }
    neighbors = _transfer_case(profiles=profiles).neighbors
    assert len(neighbors) == 4
    assert (
        neighbors
        == _transfer_case(profiles=dict(reversed(list(profiles.items())))).neighbors
    )
    assert all(n.workload.batch_size == 192 for n in neighbors)


def test_history_pool_isolates_automatic_batches(tmp_path):
    from examples.training.scheduled_runtime import fingerprint, history, workload

    fixed = dict(
        sparse_distance=9,
        sparse_rounds=4,
        sparse_workspace_mib=384,
        sparse_batch_size=192,
        sparse_shots=300,
    )
    target = dict(workflow=fixed)
    other = dict(
        fixed,
        sparse_distance=7,
        sparse_rounds=5,
        sparse_workspace_mib=256,
        sparse_batch_size=128,
    )
    automatic = dict(fixed, sparse_batch_size=None)
    for index, workflow in enumerate(
        [
            fixed,
            other,
            automatic,
            dict(automatic, sparse_autotune=True),
            dict(fixed, sparse_rounds=-1),
        ]
    ):
        p = tmp_path / str(index)
        p.mkdir()
        profile = dict(workflow=workflow)
        row = dict(
            profile=profile,
            key=fingerprint(profile),
            status="verified",
            seconds=index + 1,
            width=1,
            finished=10,
        )
        (p / "receipt.json").write_text(json.dumps(row))
    assert set(history(tmp_path, target, 20)) == {workload(fixed), workload(other)}
    assert history(tmp_path, dict(workflow=automatic), 20) == {None: {300: ([3], [])}}


def _uncertain_plan():
    from flagquantum.runtime._placement_policy import Workload

    shape = Workload(9, 4, 128, 256)
    samples = {
        Workload(7, 5, 128, 256): {64000: ([20, 20], [19, 19])},
        Workload(11, 3, 256, 512): {64000: ([25, 25], [20, 20])},
    }
    return shape, _transfer_case(
        workload=shape, workspace_mib=256, profiles=samples, shots=64000
    )


def test_probe_assessment():
    from flagquantum.runtime._placement_policy import probe_reason

    shape, plan = _uncertain_plan()
    assert probe_reason(plan, shape, 64000) == "uncertain_transfer"
    assert probe_reason(plan, shape, 1024) == "small_request"
    for reason in (
        "explicit_trial",
        "no_eligible_pair",
        "insufficient_history",
        "one_sparse_block",
    ):
        assert probe_reason(replace(plan, reason=reason), shape, 64000) == reason
    assert probe_reason(replace(plan, dual_seconds=12), shape, 64000) == "clear_margin"
    assert (
        probe_reason(replace(plan, neighbors=plan.neighbors[:1]), shape, 64000)
        == "consistent_neighbors"
    )
    assert (
        probe_reason(plan, replace(shape, workspace_mib=128), 64000)
        == "reference_over_budget"
    )
    assert probe_reason(plan, plan.neighbors[0].workload, 64000) == "close_reference"
    assert probe_reason(_model_choice(), shape, 64000) == "local_evidence"


def test_probe_corrects_parallel_cost_and_respects_pressure():
    from flagquantum.runtime._placement_policy import DeviceLoad, calibrated_times

    shape, plan = _uncertain_plan()
    pairs = [[0.164, 0.1]] * 3 + [[1.0, 0.1]]
    measured = calibrated_times(plan, 64000, pairs)
    assert measured == pytest.approx((24, 21))
    samples = {
        n.workload: {
            64000: ([n.sources[0].single_seconds] * 2, [n.sources[0].dual_seconds] * 2)
        }
        for n in plan.neighbors
    }
    args = dict(
        workload=shape,
        workspace_mib=256,
        shots=64000,
        profiles=samples,
        calibration=measured,
    )
    result = _transfer_case(**args)
    assert len(plan.devices) == 1 and len(result.devices) == 2
    assert _transfer_case(single=[30, 30], **args).single_seconds == 30
    free = DeviceLoad("a", "H", "1", 8000, 0)
    assert _transfer_case(
        devices=[free, replace(free, uuid="b", utilization=99)], **args
    ).devices == ("a",)


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        [[0.1, 0.1]] * 3,
        [[float("nan"), 0.1]] * 4,
        [[0.1, 0.5]] * 4,
        [[0.1, 0.2], [0.2, 0.1]] * 2,
    ],
)
def test_probe_rejects_invalid_or_noisy_timings(pairs):
    from flagquantum.runtime._placement_policy import calibrated_times

    _, plan = _uncertain_plan()
    with pytest.raises(ValidationError):
        calibrated_times(plan, 64000, pairs)


def test_probe_reuse_expiry_and_timeout(monkeypatch, tmp_path):
    import subprocess

    from examples.training import scheduled_runtime as sched

    shape, plan = _uncertain_plan()
    monkeypatch.setattr(sched, "_measure", lambda *_: [[0.164, 0.1]] * 4)
    pilot, times = sched._calibrate(plan, shape, 64000, [])
    assert pilot["status"] == "measured"

    def timeout(*_):
        raise subprocess.TimeoutExpired("probe", 60)

    monkeypatch.setattr(sched, "_measure", timeout)
    profile = dict(workflow=dict(sparse_shots=64000))
    p = tmp_path / "run"
    p.mkdir()
    row = dict(
        status="verified",
        key=sched.fingerprint(profile),
        profile=profile,
        finished=1,
        width=1,
        seconds=20,
        probe=pilot,
    )
    (p / "receipt.json").write_text(json.dumps(row))
    cache = []
    history = sched.history(tmp_path, profile, 100, probes=cache)
    assert history[None][64000] == ([20], [])
    hit, estimate = sched._calibrate(plan, shape, 64000, cache)
    assert hit["status"] == "cached" and hit["seconds"] == 0 and estimate == times
    stale = []
    sched.history(tmp_path, profile, 86401, probes=stale)
    assert stale == []
    different = []
    sched.history(
        tmp_path, dict(workflow=dict(sparse_shots=64001)), 100, probes=different
    )
    assert different == []
    rejected, estimate = sched._calibrate(plan, shape, 64000, stale)
    assert rejected["status"] == "rejected" and estimate is None


@pytest.mark.parametrize(
    "flag,hit,horizon,cost,expected,action",
    [
        ("auto", True, 1, 8.0, "cached", "reuse"),
        ("off", True, 1, 8.0, "skipped", None),
        ("auto", False, 1, 8.0, "skipped", "skip_cost"),
        ("auto", False, 100, 8.0, "skipped", "skip_cost"),
        ("auto", False, 44, 0.1, "measured", "probe"),
        ("off", False, 100, 8.0, "skipped", None),
    ],
)
def test_scheduler_probe_policy(
    monkeypatch, tmp_path, flag, hit, horizon, cost, expected, action
):
    import sys

    from examples.training import scheduled_runtime as scheduler

    shape, plan = _uncertain_plan()
    monkeypatch.setattr(scheduler, "_measure", lambda *_: [[0.164, 0.1]] * 4)
    pilot, _ = scheduler._calibrate(plan, shape, 64000, [])

    def history(folder, profile, now, *, probes, costs, outcomes, donors):
        if hit:
            probes.append(dict(pilot, finished=now - 1))
        costs.append((now - 1, cost))
        profiles = {
            n.workload: {
                64000: (
                    [n.sources[0].single_seconds] * 2,
                    [n.sources[0].dual_seconds] * 2,
                )
            }
            for n in plan.neighbors
        }
        if hit:
            profiles[shape] = {64000: ([], [25])}
        return profiles

    for name in ("RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(scheduler, "history", history)
    if expected != "measured":
        monkeypatch.setattr(
            scheduler, "_measure", lambda *_: pytest.fail("unexpected new probe")
        )
    monkeypatch.setattr(
        scheduler,
        "inventory",
        lambda: [scheduler.DeviceLoad(k, "H", "1", 8000, 0) for k in ("a", "b")],
    )
    monkeypatch.setattr(scheduler, "version", lambda name: "test")
    monkeypatch.setattr(scheduler, "verify", lambda *_: None)
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scheduler",
            "--runs",
            str(tmp_path),
            "--probe",
            flag,
            "--expected-runs",
            str(horizon),
            "--",
            "--sparse-distance",
            "9",
            "--sparse-rounds",
            "4",
            "--sparse-workspace-mib",
            "256",
            "--sparse-batch-size",
            "128",
            "--sparse-shots",
            "64000",
        ],
    )
    scheduler.main()
    r = json.loads(next(tmp_path.glob("*/receipt.json")).read_text())
    assert r["assessment"] == ("clear_margin" if hit else "uncertain_transfer")
    assert r["probe"]["status"] == expected
    if expected != "measured":
        assert r["probe"]["seconds"] == 0
    if action is None:
        assert r["economics"] is None
    else:
        assert r["economics"]["action"] == action
        assert r["economics"]["expected_runs"] == horizon
        if not hit:
            assert r["economics"]["cost_source"] == "recent_median"
    if expected in ("measured", "cached"):
        assert r["decision"]["single_seconds"] == pytest.approx(24)


def test_probe_cost_and_strict_payback():
    from flagquantum.runtime._placement_policy import Anchor, probe_budget

    _, plan = _uncertain_plan()
    a, b = plan.neighbors
    # Single-worker observations cannot reveal a faster untried second width.
    a = replace(a, weight=0.8, sources=(Anchor(64000, 20, 20),))
    b = replace(b, weight=0.2, sources=(Anchor(64000, 20, 15),))
    plan = replace(plan, neighbors=(a, b))
    cold = probe_budget(plan, 64000, expected_runs=1)
    assert cold.feedback_limits == (0, None)
    assert cold.cost_source == "timeout_fallback" and cold.cost_seconds == 60
    assert cold.opportunity_per_run == 1 and cold.minimum_runs == 61
    even = probe_budget(plan, 64000, expected_runs=8, costs=[90, 6, 7, 8, 9, 10])
    assert even.cost_source == "recent_median" and even.cost_seconds == 8
    assert even.minimum_runs == 9 and even.projected_net_seconds == 0
    assert not even.allow_new
    long = probe_budget(plan, 64000, expected_runs=9, costs=[60], cost_hint=8)
    assert (
        long.allow_new
        and long.cost_source == "explicit"
        and long.projected_net_seconds == 1
    )
    no_gain = probe_budget(replace(plan, devices=("a", "b")), 64000, expected_runs=100)
    assert not no_gain.allow_new and no_gain.minimum_runs is None


def test_probe_budget_can_correct_dual_selection():
    from flagquantum.runtime._placement_policy import Anchor, probe_budget

    _, plan = _uncertain_plan()
    ref = replace(plan.neighbors[0], weight=1.0, sources=(Anchor(64000, 12, 15),))
    plan = replace(plan, devices=("a", "b"), neighbors=(ref,))
    result = probe_budget(plan, 64000, expected_runs=4, cost_hint=10)
    assert result.minimum_runs is None and result.projected_savings_seconds == 3
    assert result.projected_net_seconds == -7 and not result.allow_new
    cheap = probe_budget(plan, 64000, expected_runs=4, cost_hint=2)
    assert cheap.minimum_runs == 1 and cheap.allow_new


def test_feedback_stops_at_local_switch_and_respects_existing_samples():
    from flagquantum.runtime._placement_policy import Anchor, probe_budget

    _, plan = _uncertain_plan()
    a, b = plan.neighbors
    a = replace(a, weight=0.8, sources=(Anchor(64000, 20, 21.25),))
    plan = replace(plan, neighbors=(a, replace(b, weight=0.2)))
    # Prior (21, 21). One 25 s launch leaves the single estimate below
    # 21 / 0.92. Two such launches switch the uncalibrated decision.
    cold = probe_budget(plan, 64000, expected_runs=1_000_000, cost_hint=2)
    assert cold.feedback_limits == (0, 2)
    assert cold.projected_savings_seconds == 2
    assert cold.minimum_runs is None and not cold.allow_new
    warm = probe_budget(plan, 64000, expected_runs=44, cost_hint=1.5, single=[25])
    assert warm.feedback_limits == (0, 1)
    assert warm.projected_savings_seconds == 1 and not warm.allow_new
    cheap = probe_budget(plan, 64000, expected_runs=2, cost_hint=1.5)
    assert cheap.minimum_runs == 2 and cheap.allow_new
    fixed = probe_budget(plan, 64000, expected_runs=44, cost_hint=0.1, dual=[28, 28])
    assert fixed.feedback_limits == (0, 0)
    assert not fixed.allow_new


def test_feedback_mixes_persistent_and_transient_opportunities():
    from flagquantum.runtime._placement_policy import Anchor, probe_budget

    _, plan = _uncertain_plan()
    a, b = plan.neighbors
    refs = tuple(
        replace(a, weight=w, sources=(Anchor(64000, x, y),))
        for w, x, y in ((0.6, 20, 22), (0.2, 25, 20), (0.2, 20, 15))
    )
    plan = replace(plan, neighbors=refs)
    result = probe_budget(plan, 64000, expected_runs=9, cost_hint=8)
    assert result.feedback_limits == (0, 1, None)
    assert result.opportunity_per_run == 2
    assert result.projected_savings_seconds == 10 and result.minimum_runs == 8
    assert result.allow_new


@pytest.mark.parametrize(
    "args",
    [
        dict(expected_runs=0),
        dict(expected_runs=True),
        dict(expected_runs=1_000_001),
        dict(expected_runs=3, cost_hint=0),
        dict(expected_runs=3, cost_hint=float("nan")),
        dict(expected_runs=2, cost_hint=float("inf")),
    ],
)
def test_probe_budget_invalid_values(args):
    from flagquantum.runtime._placement_policy import probe_budget

    with pytest.raises(ValidationError):
        probe_budget(_uncertain_plan()[1], 64000, **args)


def test_probe_cost_history_is_scoped_and_does_not_extend_reuse(tmp_path):
    from examples.training.scheduled_runtime import fingerprint, history

    args = dict(
        sparse_distance=9,
        sparse_rounds=4,
        sparse_workspace_mib=256,
        sparse_batch_size=128,
        sparse_shots=64000,
    )
    profile = dict(workflow=args)
    now = 800000
    for i, (age, kind, cost, changes) in enumerate(
        [
            (87000, "measured", 8, {}),
            (300, "measured", 7, dict(sparse_shots=50000)),
            (200, "cached", 9, {}),
            (100, "rejected", 3, {}),
            (50, "measured", 4, dict(sparse_rounds=5)),
            (10, "measured", -1, dict(sparse_shots=50000)),
            (700000, "measured", 5, {}),
        ]
    ):
        p = tmp_path / str(i)
        p.mkdir()
        source = dict(workflow=args | changes)
        receipt = dict(
            status="verified",
            key=fingerprint(source),
            profile=source,
            width=1,
            finished=now - age,
            seconds=18,
            probe=dict(status=kind, seconds=cost, shots_per_basis=1024),
        )
        (p / "receipt.json").write_text(json.dumps(receipt))
    probes, costs = [], []
    history(tmp_path, profile, now, probes=probes, costs=costs)
    assert probes == []
    assert sorted(costs) == [(now - 87000, 8), (now - 300, 7)]


def test_pair_cost_priority_and_shrunk_forecast():
    from flagquantum.runtime._placement_policy import Anchor, probe_budget

    _, plan = _uncertain_plan()
    a, b = plan.neighbors
    a = replace(a, weight=0.8, sources=(Anchor(64000, 20, 20),))
    b = replace(b, weight=0.2, sources=(Anchor(64000, 20, 15),))
    plan = replace(plan, neighbors=(a, b))
    args = dict(expected_runs=7, costs=[1], matched_costs=[8, 9, 10])
    base = probe_budget(plan, 64000, **args)
    assert base.cost_source == "reference_median" and base.cost_samples == 3
    assert base.cost_seconds == 9 and not base.allow_new
    positive = probe_budget(plan, 64000, ratios=[float("nan"), -1, 2], **args)
    assert positive.gain_multiplier == pytest.approx(4 / 3)
    assert positive.paired_shot_counts == 1 and positive.raw_opportunity_per_run == 1
    assert positive.minimum_runs == 7 and positive.allow_new
    negative = probe_budget(plan, 64000, ratios=[0, 0], cost_hint=4, **args)
    assert negative.gain_multiplier == 0.5 and not negative.allow_new
    assert negative.cost_samples == 0 and negative.cost_source == "explicit"
    assert negative.minimum_runs == 9


def test_verified_paired_feedback_and_support(tmp_path):
    from dataclasses import asdict

    from examples.training._probe_history import gain_ratios, pair_costs
    from examples.training.scheduled_runtime import fingerprint, history

    shape, plan = _uncertain_plan()
    args = dict(
        sparse_distance=shape.distance,
        sparse_rounds=shape.rounds,
        sparse_workspace_mib=shape.workspace_mib,
        sparse_batch_size=shape.batch_size,
        sparse_shots=64000,
    )
    profile = dict(workflow=args)

    def write(i, width, t, **extra):
        sub = tmp_path / str(i)
        sub.mkdir()
        source = dict(workflow=dict(args, sparse_shots=60000))
        row = dict(
            profile=source,
            key=fingerprint(source),
            finished=i,
            status="verified",
            width=width,
            seconds=t,
        )
        row.update(extra)
        (sub / "receipt.json").write_text(json.dumps(row))

    pilot = dict(
        status="measured",
        shots_per_basis=1024,
        seconds=9,
        reference=asdict(plan.neighbors[0].workload),
        original_devices=["x"],
    )
    write(1, 1, 25)
    write(
        2,
        2,
        20,
        single=[],
        dual=[],
        assessment="uncertain_transfer",
        decision=asdict(plan),
        probe=pilot,
        economics=dict(
            action="probe",
            feedback_limits=[0, 1],
            raw_opportunity_per_run=4,
            opportunity_per_run=1,
        ),
    )
    write(3, 1, 25, probe=dict(pilot, status="cached"))
    write(4, 2, 20, probe=dict(pilot, reference={}))
    write(5, 1, 25, status="failed")
    write(6, 1, 25)

    def read(now):
        out = []
        history(tmp_path, profile, now, outcomes=out)
        return out

    assert gain_ratios(read(5), plan, 64000, (0, 1)) == []
    rows = read(6)
    assert pair_costs(rows, plan) == [9]
    assert gain_ratios(rows, plan, 64000, (0, 1)) == [1.25]
    assert gain_ratios(rows, plan, 64000, (0, None)) == []
    assert gain_ratios(rows, plan, 60000, (0, 1)) == []
    assert gain_ratios(rows, plan, 40000, (0, 1)) == []
    assert (
        gain_ratios(rows, replace(plan, neighbors=plan.neighbors[::-1]), 64000, (0, 1))
        == []
    )
    assert read(700000) == []
    for row in rows:
        if row["width"] == 2:
            row["seconds"] = 30
    assert gain_ratios(rows, plan, 64000, (0, 1)) == [0]


def test_cross_workload_transfer_support_and_rejection():
    from dataclasses import asdict

    from examples.training._probe_history import transfer_gain

    shape, plan = _uncertain_plan()
    a = replace(shape, rounds=3)
    b = replace(shape, rounds=5)
    c = replace(shape, batch_size=140)

    def records(gain):
        rows = [
            dict(
                profile=dict(workflow=dict(sparse_shots=60000)),
                width=w,
                seconds=t,
                finished=i,
            )
            for i, (w, t) in enumerate(
                [(1, 25), (2, 25 - gain), (1, 25), (2, 25 - gain)]
            )
        ]
        rows[0].update(
            single=[],
            dual=[],
            assessment="uncertain_transfer",
            decision=asdict(plan),
            economics=dict(
                action="skip_cost", opportunity_per_run=4, feedback_limits=[0, 1]
            ),
        )
        return rows

    def score(donors):
        return transfer_gain(shape, donors, plan, 64000, (0, 1))

    high = records(8)
    low = records(0)
    assert score({a: high, b: high}).multiplier == pytest.approx(1.2)
    assert score({a: low, b: low}).multiplier == pytest.approx(0.8)
    full = score({a: high, b: high, c: high})
    assert full.multiplier == 1.25 and full.geometries == 3
    assert score({a: high, b: low}).reason == "disagreement"
    assert score({a: high, b: records(5)}).reason == "disagreement"
    assert score({a: high, b: records(4)}).multiplier == 1
    for source in (
        shape,
        replace(a, batch_size=140),
        replace(b, rounds=6),
        replace(b, workspace_mib=512),
        replace(b, batch_size=256),
    ):
        result = score({a: high, source: high})
        assert result.multiplier == 1 and result.reason == "insufficient_support"
    assert score({a: high, b: high[:-1]}).weight == 0
    assert score({a: high, b: high, c: low}).multiplier == 1


def test_transfer_budget_defers_to_local_evidence():
    from flagquantum.runtime._placement_policy import probe_budget

    _, plan = _uncertain_plan()
    args = dict(expected_runs=50, transfer_factor=1.2)
    assert probe_budget(plan, 64000, **args).gain_multiplier == 1.2
    for local in (dict(single=[19]), dict(dual=[22])):
        assert probe_budget(plan, 64000, **args, **local).gain_multiplier == 1
    assert probe_budget(
        plan, 64000, **args, ratios=[0]
    ).gain_multiplier == pytest.approx(2 / 3)
    for factor in (0.74, 1.26, True, float("nan")):
        with pytest.raises(ValidationError):
            probe_budget(plan, 64000, expected_runs=2, transfer_factor=factor)
