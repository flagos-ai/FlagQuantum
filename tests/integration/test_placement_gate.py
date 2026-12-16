"""CPU contracts for paired placement measurement and regression decisions."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from examples.training import placement_benchmark as benchmark
from examples.training import placement_gate as gate

pytestmark = pytest.mark.benchmark_contract


def test_gate_does_not_average_away_regressions():
    candidate = [gate.Launch(2, 13, 10, 2, True)] * 2
    baseline = [gate.Launch(1, 12, 11.5, 0, False)] * 2
    result = gate.score(candidate, baseline, gate.Limits())
    assert result["preferred_cards"] == 2
    assert result["accuracy"] == 1
    assert result["failures"] == ["net_time", "probe_cost", "negative_transfer"]
    result = gate.score(baseline, candidate, gate.Limits())
    assert result["failures"] == ["placement_accuracy"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, True, 0, 1.5])
def test_invalid_cost_or_incomplete_trace(bad):
    with pytest.raises(ValueError):
        gate.score(
            [gate.Launch(2, bad, 2, 0, False)] * 2,
            [gate.Launch(1, 3, 2, 0, False)] * 2,
            gate.Limits(),
        )


def test_no_oracle_without_both_widths():
    group = [gate.Launch(2, 12, 10, 0, False)] * 2
    with pytest.raises(ValueError, match="each width"):
        gate.score(group, group, gate.Limits())


def test_measure_and_audit(tmp_path, monkeypatch, capsys):
    seed = tmp_path / "history" / "shared" / "receipt.json"
    seed.parent.mkdir(parents=True)
    seed.write_text("{}")
    trace = tmp_path / "trace"
    launches = []
    clock = [0.0]
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])

    def worker(command, check):
        assert check

        def option(name):
            return command[command.index(name) + 1]

        arm = option("--probe")
        horizon = int(option("--expected-runs"))
        launches.append((arm, horizon))
        folder = Path(option("--runs")) / str(len(launches))
        folder.mkdir()
        width = 1 if arm == "auto" else 2
        elapsed = 10 if width == 1 else 13
        paid = arm == "auto" and horizon == 2
        clock[0] += elapsed + int(paid)
        row = dict(
            status="verified",
            width=width,
            finished=clock[0],
            seconds=elapsed,
            profile=dict(workflow=dict(sparse_shots=100)),
            probe=dict(status="measured" if paid else "skipped", seconds=int(paid)),
            economics=dict(transfer=dict(reason="applied")) if paid else None,
        )
        (folder / "receipt.json").write_text(json.dumps(row))
        digest = hashlib.sha256(b"test").hexdigest()
        for name in ("verified.qasm", "sparse_x.stim", "sparse_z.stim"):
            (folder / name).write_bytes(b"test")
        basis = dict(
            shots=100,
            placements=[dict(shots=100 // width) for _ in range(width)],
            sha256=digest,
            input_sha256=digest,
            prediction_sha256=digest,
            errors=0,
            raw_flips=0,
        )
        report = dict(
            placement=dict(world_size=width, training_and_decoder="cuda"),
            training=dict(sharded=width == 2),
            sparse_memory=dict(world_size=width, bases=dict(x=basis, z=basis)),
            verification=dict(fidelity=1, energy=0),
            deployment=dict(qasm_sha256=digest),
        )
        (folder / "report.json").write_text(json.dumps(report))

    monkeypatch.setattr(benchmark.subprocess, "run", worker)
    benchmark.measure(trace, seed.parents[1], 2, ["--sparse-distance", "7"], 10.95)
    assert launches == [("auto", 2), ("off", 2), ("off", 1), ("auto", 1)]
    assert seed.read_text() == "{}"
    argv = ["gate", "--case", str(trace), "auto", "off"]
    monkeypatch.setattr(sys, "argv", argv)
    assert gate.main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["negative_transfer_rate"] == 0
    assert summary["cases"][0]["candidate_seconds"] == 21
    monkeypatch.setattr(sys, "argv", argv + ["--min-saved-percent", "25"])
    assert gate.main() == 1
    assert json.loads(capsys.readouterr().out)["cases"][0]["failures"] == ["net_time"]
    (trace / "auto" / "1" / "verified.qasm").write_bytes(b"tamper")
    with pytest.raises(SystemExit) as exc:
        gate.main()
    assert exc.value.code == 2


def test_cold_decision_replay():
    """Check the current policy on fixed, rounded paired timings, without a GPU."""
    from dataclasses import asdict

    from examples.training._probe_history import transfer_gain
    from flagquantum.runtime._placement_policy import (
        DeviceLoad,
        Workload,
        calibrated_times,
        choose_placement,
        probe_budget,
        probe_reason,
    )

    devices = [DeviceLoad(k, "test", "1", 80000, 0) for k in ("a", "b")]
    target = Workload(7, 5, 132, 512)
    shots = 35001
    refs = {
        Workload(11, 6, 120, 512): {shots: ([25.90] * 2, [22.45] * 2)},
        Workload(7, 3, 256, 256): {shots: ([11.54] * 2, [14.57] * 2)},
    }
    options = dict(workload=target, workspace_mib=512, profiles=refs, shots=shots)
    initial = choose_placement(devices, **options)
    assert probe_reason(initial, target, shots) == "uncertain_transfer"
    assert len(initial.devices) == 2
    before = probe_budget(initial, shots, expected_runs=18, cost_hint=10.95)
    assert not before.allow_new
    records = [
        dict(
            finished=i,
            profile=dict(workflow=dict(sparse_shots=32769)),
            width=w,
            seconds=t,
        )
        for i, (w, t) in enumerate(((2, 16), (1, 14), (1, 14), (2, 16)))
    ]
    records[0].update(
        single=[],
        dual=[],
        assessment="uncertain_transfer",
        decision=asdict(initial),
        economics=dict(
            action="skip_cost", feedback_limits=[0, None], opportunity_per_run=0.5
        ),
    )
    evidence = transfer_gain(
        target,
        {Workload(7, 5, 128, 512): records, Workload(7, 6, 140, 512): records},
        initial,
        shots,
        before.feedback_limits,
    )
    after = probe_budget(
        initial,
        shots,
        expected_runs=18,
        cost_hint=10.95,
        transfer_factor=evidence.multiplier,
    )
    assert after.allow_new and after.minimum_runs == 18
    calibration = calibrated_times(initial, shots, [[0.148, 0.464]] * 4)
    groups = []
    for corrected in (True, False):
        group = []
        samples = ([], [])
        for i in range(18):
            plan = choose_placement(
                devices,
                **options,
                single=samples[0],
                dual=samples[1],
                calibration=calibration if corrected else None,
            )
            width = len(plan.devices)
            worker = 14 if width == 1 else 16
            samples[width - 1].append(worker)
            probe = 11 if corrected and i == 0 else 0
            group.append(
                gate.Launch(width, worker + probe, worker, probe, corrected and i == 0)
            )
        groups.append(group)
    result = gate.score(*groups, gate.Limits(min_saved_percent=5))
    assert result["failures"] == [] and result["accuracy"] == 1
    assert result["probe_seconds"] == 11


@pytest.mark.parametrize(
    "single,dual,horizon,mode,cards,reason",
    [
        ([], [16], 17, "auto", "auto", "sample_single"),
        ([14], [16], 16, "auto", "auto", "predicted_single_preferred"),
        ([], [16, 16], 16, "auto", "auto", "sample_single"),
        ([14], [16, 16], 15, "auto", "auto", "sample_single"),
        ([], [19, 19], 16, "auto", "auto", "sample_single"),
        ([], [16], 1, "auto", "auto", "predicted_dual_advantage"),
        ([], [19], 17, "auto", "auto", "predicted_dual_advantage"),
        ([], [16, 20], 16, "auto", "auto", "predicted_dual_advantage"),
        ([18], [16, 16], 16, "auto", "auto", "predicted_dual_advantage"),
        ([14, 14], [16, 16], 15, "auto", "auto", "insufficient_dual_advantage"),
        ([], [16, 16], 6, "auto", "auto", "predicted_dual_advantage"),
        ([], [16, 16], 16, "off", "auto", "predicted_dual_advantage"),
        ([], [16, 16], 16, "auto", "2", "explicit_trial"),
    ],
)
def test_one_sided_worker_feedback(
    tmp_path, monkeypatch, single, dual, horizon, mode, cards, reason
):
    from examples.training import scheduled_runtime as sched

    shots = 35001
    target = sched.Workload(7, 5, 132, 512)
    profiles = {
        sched.Workload(11, 6, 120, 512): {shots: ([25.9] * 2, [22.45] * 2)},
        sched.Workload(7, 3, 256, 256): {shots: ([11.54] * 2, [14.57] * 2)},
        target: {shots: (single, dual)},
    }
    for name in ("RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sched, "history", lambda *a, **kw: profiles)
    monkeypatch.setattr(
        sched,
        "inventory",
        lambda: [sched.DeviceLoad(k, "H", "1", 80000, 0) for k in ("a", "b")],
    )
    monkeypatch.setattr(sched, "version", lambda name: "test")
    monkeypatch.setattr(sched, "_measure", lambda *_: pytest.fail("extra probe"))
    monkeypatch.setattr(sched, "verify", lambda *_: None)
    launches = []
    monkeypatch.setattr(
        sched.subprocess,
        "run",
        lambda *a, **kw: launches.append(kw["env"]["CUDA_VISIBLE_DEVICES"]),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scheduler",
            "--runs",
            str(tmp_path),
            "--probe",
            mode,
            "--cards",
            cards,
            "--expected-runs",
            str(horizon),
            "--",
            "--sparse-distance",
            "7",
            "--sparse-rounds",
            "5",
            "--sparse-shots",
            str(shots),
            "--sparse-workspace-mib",
            "512",
            "--sparse-batch-size",
            "132",
        ],
    )
    sched.main()
    rec = json.loads(next(tmp_path.glob("*/receipt.json")).read_text())
    assert rec["decision"]["reason"] == reason
    assert launches == [",".join(rec["decision"]["devices"])]
    if reason == "sample_single":
        assert rec["width"] == 1 and rec["sampling"]["allowed"]
        assert (
            rec["sampling"]["estimated_extra_seconds"]
            <= rec["sampling"]["budget_seconds"]
        )
    elif horizon == 6:
        assert not rec["sampling"]["allowed"]


@pytest.fixture
def simulated_launch(tmp_path, monkeypatch):
    """Exercise real receipt feedback across launches with a synthetic worker."""
    from types import SimpleNamespace

    from examples.training import scheduled_runtime as sched

    for key in ("RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    available = [sched.DeviceLoad(key, "H", "1", 80000, 0) for key in ("a", "b")]
    devices = available.copy()
    clock = 1000.0
    duration = 0
    launched = []

    def worker(cmd, *, env, **kwargs):
        nonlocal clock
        visible = env["CUDA_VISIBLE_DEVICES"]
        launched.append(visible)
        assert ("torch.distributed.run" in cmd) == ("," in visible)
        clock += duration

    monkeypatch.setattr(
        sched, "time", SimpleNamespace(time=lambda: clock, perf_counter=lambda: clock)
    )
    monkeypatch.setattr(sched, "inventory", lambda: devices)
    monkeypatch.setattr(sched, "version", lambda name: "test")
    monkeypatch.setattr(sched, "verify", lambda *_: None)
    monkeypatch.setattr(
        sched, "_measure", lambda *_: pytest.fail("unexpected calibration")
    )
    monkeypatch.setattr(sched.subprocess, "run", worker)

    def run(
        shape,
        seconds,
        cards="auto",
        remaining=1,
        mode="auto",
        repeat=1,
        objective="latency",
        hysteresis=False,
        recovery=False,
    ):
        nonlocal duration
        duration = seconds
        argv = [
            "scheduler",
            "--runs",
            str(tmp_path),
            "--cards",
            cards,
            "--objective",
            objective,
            "--expected-runs",
            str(remaining),
            "--probe",
            mode,
            "--probe-cost-seconds",
            "10.95",
            *(["--hysteresis"] if hysteresis else []),
            *(["--adaptive-recovery"] if recovery else []),
            "--",
            "--sparse-shots",
            "35001",
            "--repeat",
            str(repeat),
        ]
        for key, value in zip(
            ("distance", "rounds", "batch-size", "workspace-mib"), shape, strict=True
        ):
            argv.extend(["--sparse-" + key, str(value)])
        monkeypatch.setattr(sys, "argv", argv)
        sched.main()

    return run, devices, launched


def test_dual_preference_recovers_after_trial_and_device_pressure(
    tmp_path, simulated_launch
):
    from dataclasses import replace

    from flagquantum.errors import ValidationError

    run, devices, launched = simulated_launch
    available = devices.copy()
    for shape, timings in [
        ((11, 6, 120, 512), (25.9, 22.45)),
        ((7, 3, 256, 256), (11.54, 14.57)),
    ]:
        for width in (1, 2, 2, 1):
            run(shape, timings[width - 1], str(width))

    target = (7, 5, 132, 512)
    launched.clear()
    for i, duration in enumerate((16, 23, 16)):
        run(target, duration, remaining=18 - i)
    assert launched == ["a,b", "a", "a,b"]
    devices[0] = replace(available[0], utilization=95)
    run(target, 23, remaining=15)
    assert launched[-1] == "b"
    devices[1] = replace(available[1], free_mib=2000)
    with pytest.raises(ValidationError, match="no eligible"):
        run(target, 16, remaining=14)
    assert len(launched) == 4
    devices[:] = available
    run(target, 16, remaining=14)
    assert launched[-1] == "a,b"
    receipts = sorted(
        (json.loads(p.read_text()) for p in tmp_path.glob("*/receipt.json")),
        key=lambda r: r["finished"],
    )
    assert len(receipts) == 13
    assert [r["decision"]["reason"] for r in receipts[-5:]] == [
        "predicted_dual_advantage",
        "sample_single",
        "predicted_dual_advantage",
        "no_eligible_pair",
        "measured_dual_advantage",
    ]


def test_batch_range_can_block_and_restore_dual_transfer():
    """Only directly measured references in range can support a transfer."""
    from flagquantum.experimental.workflows import (
        DeviceLoad,
        Workload,
        choose_placement,
    )

    devices = [DeviceLoad(key, "H", "1", 80000, 0) for key in ("a", "b")]
    shots = 35001
    target = Workload(11, 6, 122, 512)
    refs = {Workload(11, 6, 120, 512): {shots: ([26, 26], [22, 23])}}
    for batch in (256, 245, 244, 224):
        profiles = {**refs, Workload(7, 3, batch, 256): {shots: ([11, 12], [14, 15])}}
        plan = choose_placement(
            devices,
            workspace_mib=512,
            shots=shots,
            workload=target,
            profiles=profiles,
            single=[26, 27],
        )
        if batch > 2 * target.batch_size:
            assert plan.reason == "insufficient_history"
            assert not plan.neighbors and len(plan.devices) == 1
        else:
            assert plan.reason == "predicted_dual_advantage"
            assert len(plan.neighbors) == len(plan.devices) == 2


@pytest.mark.parametrize(
    "first,second,expected",
    [
        (23, 23, ["a,b", "a,b", "a,b"]),
        (27, 27, ["a,b", "a", "a"]),
        (25, 25, ["a,b", "a,b", "a"]),
    ],
)
def test_dual_trial_feedback(tmp_path, simulated_launch, first, second, expected):
    run, _, launches = simulated_launch
    shape = (11, 6, 122, 512)
    for horizon, seconds in zip(
        range(12, 7, -1), (26, 26, first, second, second), strict=True
    ):
        run(shape, seconds, remaining=horizon)
    assert launches == ["a", "a", *expected]
    records = sorted(
        (json.loads(f.read_text()) for f in tmp_path.glob("*/receipt.json")),
        key=lambda r: r["finished"],
    )
    assert len(records) == 5
    sample = records[2]["sampling"]
    assert records[2]["decision"]["reason"] == "sample_dual"
    assert sample["estimated_extra_seconds"] == sample["budget_seconds"] == 26
    if first == 27:
        assert records[3]["sampling"]["reason"] == "slow_dual"
    else:
        assert records[3]["sampling"]["remaining_samples"] == 1
        assert records[4]["sampling"] is None


@pytest.mark.parametrize(
    "case",
    ["short", "unstable", "off", "repeat", "explicit", "busy", "different_model"],
)
def test_dual_trial_respects_limits(simulated_launch, case):
    from dataclasses import replace

    run, devices, launches = simulated_launch
    shape = (11, 6, 122, 512)
    run(shape, 26)
    run(shape, 40 if case == "unstable" else 26)
    if case == "busy":
        devices[1] = replace(devices[1], utilization=99)
    if case == "different_model":
        devices[1] = replace(devices[1], model="other")
    run(
        shape,
        26,
        remaining=9 if case == "short" else 12,
        mode="off" if case == "off" else "auto",
        cards="1" if case == "explicit" else "auto",
        repeat=2 if case == "repeat" else 1,
    )
    assert launches == ["a"] * 3


@pytest.mark.parametrize(
    "dual,expected",
    [
        (9.3, [1, 1, 1]),
        (9.2, [2, 1, 1]),
        (8.0, [2, 1, 1]),
        (7.5, [2, 2, 1]),
        (5.0, [2, 2, 1]),
        (4.5, [2, 2, 2]),
    ],
)
def test_shared_timings_respect_objective(simulated_launch, tmp_path, dual, expected):
    run, _, launches = simulated_launch
    shape = (9, 5, 144, 512)
    for width in (1, 2, 2, 1):
        run(shape, 100 if width == 1 else 10 * dual, cards=str(width), objective="cost")
    assert launches == ["a", "a,b", "a,b", "a"]
    for mode, width in zip(("latency", "balanced", "cost"), expected, strict=True):
        run(shape, 10 * dual if width == 2 else 100, objective=mode)
    rows = sorted(
        (json.loads(p.read_text()) for p in tmp_path.glob("*/receipt.json")),
        key=lambda r: r["finished"],
    )[-3:]
    assert [r["width"] for r in rows] == expected
    assert [r["objective"] for r in rows] == ["latency", "balanced", "cost"]
    assert all(r["worker_card_seconds"] == r["seconds"] * r["width"] for r in rows)


@pytest.mark.parametrize("objective", ["cost", "balanced"])
def test_resource_objectives_do_not_speculate(simulated_launch, objective):
    run, _, launches = simulated_launch
    for horizon in (20, 19, 18, 17):
        run((11, 6, 122, 512), 27, remaining=horizon, objective=objective)
    assert launches == ["a"] * 4


@pytest.mark.parametrize(
    "durations,expected",
    [([4, 4], "a"), ([4, 5], "a,b"), ([6, 6], "a,b"), ([None, 4], "a,b")],
)
def test_dual_trial_uses_observed_sparse_share(
    simulated_launch, monkeypatch, tmp_path, durations, expected
):
    from examples.training import scheduled_runtime as sched

    run, _, launches = simulated_launch
    series = iter([*durations, 4])
    monkeypatch.setattr(sched, "verify", lambda *_: next(series))
    for horizon in (12, 11, 10):
        run((7, 4, 192, 384), 10, remaining=horizon)
    assert launches == ["a", "a", expected]
    row = max(
        (json.loads(p.read_text()) for p in tmp_path.glob("*/receipt.json")),
        key=lambda r: r["finished"],
    )
    if expected == "a":
        assert row["sampling"]["reason"] == "low_sparse_share"


def test_gate_separates_resource_score_from_elapsed_time():
    baseline = [gate.Launch(2, 10, 9, 0, False)] * 2
    candidate = [gate.Launch(1, 12, 11, 0, False, "cost")] * 2
    result = gate.score(candidate, baseline, gate.Limits())
    assert result["saved_percent"] == -20
    assert result["objective_saved_percent"] == pytest.approx(100 * 7 / 18)
    assert not result["failures"]
    with pytest.raises(ValueError, match="objective"):
        gate.score([candidate[0], baseline[0]], baseline, gate.Limits())


@pytest.mark.parametrize("shots", ["0", "65537"])
def test_invalid_sparse_shots_fail_before_trace_creation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], shots: str
) -> None:
    root = tmp_path / "trace"
    with pytest.raises(SystemExit) as exc:
        benchmark.measure(
            root,
            tmp_path / "missing",
            2,
            ["--sparse-distance", "9", "--sparse-shots", shots],
            None,
        )
    assert exc.value.code == 2
    assert "--sparse-shots: expected 1..65536" in capsys.readouterr().err
    assert not root.exists()


@pytest.mark.parametrize("shots", [1, 65536])
def test_sparse_shot_limits_are_inclusive(shots: int) -> None:
    args = benchmark.arguments().parse_args(["--sparse-shots", str(shots)])
    assert args.sparse_shots == shots


@pytest.mark.parametrize("objective", ["latency", "cost"])
def test_hysteresis_requires_balanced(simulated_launch, objective, capsys):
    run, _, launched = simulated_launch
    with pytest.raises(SystemExit) as exc:
        run((9, 6, 48, 512), 100, objective=objective, hysteresis=True)
    assert exc.value.code == 2
    assert "--hysteresis requires --objective balanced" in capsys.readouterr().err
    assert not launched


@pytest.mark.parametrize(
    "previous,dual,expected",
    [
        (1, 78, 1),
        (1, 77.99, 2),
        (2, 82, 2),
        (2, 82.01, 1),
        (None, 80, 1),
        (None, 79.99, 2),
        (1, 79, 1),
        (2, 81, 2),
    ],
)
def test_balanced_hysteresis_thresholds(previous, dual, expected):
    from examples.training import scheduled_runtime as sched

    plan = sched.Placement(("a", "b"), "measured_dual_advantage", 100, dual, (), ())
    assert len(sched._apply_objective(plan, "balanced", previous).devices) == expected


@pytest.mark.parametrize("reason", ["explicit_trial", "predicted_dual_advantage"])
def test_hysteresis_does_not_override_explicit_or_predicted_width(reason):
    from examples.training import scheduled_runtime as sched

    plan = sched.Placement(("a", "b"), reason, 100, 79, (), ())
    assert sched._apply_objective(plan, "balanced", 1) == plan


def test_hysteresis_feedback_isolated_from_overrides_and_pressure(
    simulated_launch, tmp_path
):
    from dataclasses import replace

    run, devices, launched = simulated_launch
    shape = (9, 6, 48, 512)
    for w in (1, 2, 2, 1):
        run(shape, 100 if w == 1 else 79, cards=str(w))
    opts = dict(objective="balanced", hysteresis=True)
    run(shape, 81, **opts)
    run(shape, 81, cards="2", **opts)
    run(shape, 81, cards="2", **opts)
    run(shape, 100, objective="balanced")
    run(shape, 100, cards="1", **opts)
    original = devices[1]
    devices[1] = replace(original, utilization=99)
    run(shape, 100, **opts)
    devices[1] = original
    run(shape, 86, **opts)
    assert launched[4:] == ["a,b", "a,b", "a,b", "a", "a", "a", "a,b"]
    rows = sorted(
        (json.loads(p.read_text()) for p in tmp_path.glob("*/receipt.json")),
        key=lambda r: r["finished"],
    )
    assert rows[4]["previous_width"] is None
    assert rows[-1]["previous_width"] == 2
    assert rows[-1]["decision"]["reason"] == "hysteresis_dual"
    for _ in range(3):
        run(shape, 86, **opts)
    assert launched[-3:] == ["a,b", "a,b", "a"]


def test_hysteresis_single_does_not_transfer_across_workloads(
    simulated_launch, tmp_path
):
    run, _, launched = simulated_launch
    opts = dict(objective="balanced", hysteresis=True)
    for batch, dual in ((48, 81), (49, 79)):
        shape = (9, 6, batch, 512)
        for w in (1, 2, 2, 1):
            run(shape, 100 if w == 1 else dual, cards=str(w))
        run(shape, 105, **opts)
        if batch == 48:
            run(shape, 105, **opts)
            run(shape, 105, **opts)
            assert launched[-3:] == ["a", "a", "a"]
            assert any(
                json.loads(p.read_text())["decision"]["reason"] == "hysteresis_single"
                for p in tmp_path.glob("*/receipt.json")
            )
    assert launched[-1] == "a,b"


@pytest.mark.parametrize(
    "initial,slower,expected",
    [(75, 90, ["a,b"] * 3 + ["a"]), (85, 115, ["a"] * 3 + ["a,b"])],
)
def test_balanced_hysteresis_responds_to_sustained_slowdown(
    simulated_launch, initial, slower, expected
):
    run, _, launched = simulated_launch
    shape = (9, 6, 48, 512)
    for w in (1, 2, 2, 1):
        run(shape, 100 if w == 1 else initial, cards=str(w))
    opts = dict(objective="balanced", hysteresis=True)
    run(shape, initial if initial < 80 else 100, **opts)
    launched.clear()
    for _ in range(4):
        run(shape, slower, **opts)
    assert launched == expected


def _seed_slowdown(run, former=2, slow=95):
    shape = (9, 6, 48, 512)
    old, current = (79, 100) if former == 2 else (95, 80)
    for _ in range(2):
        run(shape, current, cards=str(3 - former))
    for seconds in [old] * 5 + [slow] * 3:
        run(shape, seconds, cards=str(former))
    for _ in range(3):
        run(shape, current, objective="balanced", hysteresis=True)
    return shape


def _latest_receipt(root: Path) -> dict:
    return max(
        (json.loads(path.read_text()) for path in root.glob("*/receipt.json")),
        key=lambda r: r["finished"],
    )


@pytest.mark.parametrize("former,slow,normal", [(2, 95, 79), (1, 120, 95)])
def test_recovery_confirms_return_and_discounts_only_for_opt_in(
    tmp_path, simulated_launch, former, slow, normal
):
    run, _, launches = simulated_launch
    shape = _seed_slowdown(run, former, slow)
    args = dict(remaining=4, objective="balanced", hysteresis=True)
    run(shape, normal, recovery=True, **args)
    trial = _latest_receipt(tmp_path)
    assert trial["width"] == former
    assert trial["adaptive_recovery"] is True
    assert trial["decision"]["reason"] == "recovery_trial"
    assert 0 < trial["recovery"]["estimated_penalty"] <= trial["recovery"]["budget"]
    run(shape, normal, recovery=True, **args)
    after = _latest_receipt(tmp_path)
    assert after["width"] == former
    assert after["previous_width"] is None
    assert after["recovery"]["action"] == "discount"
    assert slow not in after["dual" if former == 2 else "single"]
    run(shape, 100, **args)
    raw = _latest_receipt(tmp_path)
    assert raw["adaptive_recovery"] is False
    assert raw["recovery"] is None
    assert slow in raw["dual" if former == 2 else "single"]
    assert len(launches) == 16


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "off"},
        {"cards": "1"},
        {"remaining": 2},
        {"recovery": False},
    ],
)
def test_recovery_respects_controls(tmp_path, simulated_launch, options):
    run, _, _ = simulated_launch
    shape = _seed_slowdown(run)
    args = dict(objective="balanced", remaining=4, recovery=True)
    run(shape, 100, **{**args, **options})
    row = _latest_receipt(tmp_path)
    assert row["width"] == 1
    assert row["adaptive_recovery"] is options.get("recovery", True)
    if "remaining" in options:
        assert row["recovery"]["action"] == "defer"
    else:
        assert row["recovery"] is None


def test_recovery_cannot_override_pressure(tmp_path, simulated_launch):
    from dataclasses import replace

    run, devices, _ = simulated_launch
    shape = _seed_slowdown(run)
    devices[1] = replace(devices[1], utilization=99)
    run(shape, 100, objective="balanced", remaining=4, recovery=True)
    assert _latest_receipt(tmp_path)["decision"]["reason"] == "no_eligible_pair"


def test_recovery_isolates_workloads(tmp_path, simulated_launch):
    run, _, _ = simulated_launch
    _seed_slowdown(run)
    shape = (9, 6, 49, 512)
    for width in (2, 2, 1, 1, 1):
        run(shape, 100 if width == 1 else 95, cards=str(width))
    run(shape, 100, objective="balanced", remaining=4, recovery=True)
    assert _latest_receipt(tmp_path)["recovery"] is None


@pytest.mark.parametrize("objective", ["latency", "cost"])
def test_recovery_requires_balanced(simulated_launch, objective, capsys):
    run, _, launches = simulated_launch
    with pytest.raises(SystemExit):
        run((9, 6, 48, 512), 10, objective=objective, recovery=True)
    assert (
        "--adaptive-recovery requires --objective balanced" in capsys.readouterr().err
    )
    assert not launches


def test_unsuccessful_recheck_is_not_repeated(simulated_launch, tmp_path):
    run, _, launches = simulated_launch
    shape = _seed_slowdown(run)
    launches.clear()
    for t in [95] + [100] * 12:
        run(shape, t, objective="balanced", remaining=10, recovery=True)
    assert launches == ["a,b"] + ["a"] * 12
    assert _latest_receipt(tmp_path)["recovery"] is None


@pytest.mark.parametrize(
    "times,action",
    [
        ([80] * 3 + [95] * 3, None),
        ([79] * 3 + [79, 95, 95], None),
        ([79] * 3 + [95] * 2, None),
        ([79] * 3 + [95] * 3, "trial"),
        ([79] * 3 + [125] * 3, "defer"),
    ],
)
def test_recovery_detection_and_budget_cap(times, action):
    from examples.training._placement_recovery import assess_recovery

    rows = [dict(width=2, seconds=t) for t in times] + [dict(width=1, seconds=100)] * 3
    proposal = assess_recovery(rows, 1, 10000)
    assert (proposal.action if proposal else None) == action
    if proposal:
        assert proposal.budget == 50
