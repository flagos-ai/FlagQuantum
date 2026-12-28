"""A capacity campaign varies deployment and terminates only its own workers."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from tools.validation import run_mps_capacity_series as series

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("inherited_index", [False, True])
def test_reserved_pair_restores_exact_source_and_reruns_the_same_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inherited_index: bool,
) -> None:
    runner_index = tmp_path / "runner.index"
    index_bytes = b"external runner index must remain untouched\n"
    if inherited_index:
        runner_index.write_bytes(index_bytes)
        monkeypatch.setenv("GIT_INDEX_FILE", str(runner_index))
    workflow = (
        Path(__file__).resolve().parents[2] / ".github/workflows/scheduled-hardware.yml"
    )
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    producer = jobs["prepare-mps-source"]
    consumer = jobs["mps-capacity-series"]
    assert "flagquantum-a100-cpu-entry" not in producer["runs-on"]
    assert "'flagquantum-a100-cpu'" in producer["runs-on"]
    assert "'ubuntu-latest'" in producer["runs-on"]
    assert (
        "github.event.pull_request.head.repo.full_name == github.repository"
        in producer["runs-on"]
    )
    assert (
        producer["outputs"]["artifact-key"]
        == "${{ steps.pack-source.outputs.artifact-key }}"
    )
    download = next(
        s
        for s in consumer["steps"]
        if s.get("uses", "").startswith("actions/download-artifact@")
    )
    assert (
        "${{ needs.prepare-mps-source.outputs.artifact-key }}"
        in download["with"]["name"]
    )
    pack = next(s["run"] for s in producer["steps"] if s.get("id") == "pack-source")
    restore = next(
        s["run"]
        for s in consumer["steps"]
        if s.get("name") == "Restore and verify this run's exact source commit"
    )
    source, target, temporary = (
        tmp_path / name for name in ("source", "target", "temporary")
    )
    for directory in (source, target, temporary):
        directory.mkdir()
    env = dict(
        {key: value for key, value in os.environ.items() if key != "GIT_INDEX_FILE"},
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        RUNNER_TEMP=str(temporary),
        TRAINING_PROFILE="exact",
        GITHUB_RUN_ID="123",
        GITHUB_RUN_ATTEMPT="1",
        GITHUB_OUTPUT=str(temporary / "output"),
    )

    def run(
        command: list[str], cwd: Path, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            cwd=cwd,
            env=env,
            check=check,
            capture_output=True,
            text=True,
            timeout=20,
        )

    for args in (
        ("init",),
        ("config", "user.name", "FlagQuantum"),
        ("config", "user.email", "liuwei.chem.phys@gmail.com"),
    ):
        run(["git", *args], source)
    run(["git", "commit", "--allow-empty", "-m", "unpacked ancestor"], source)
    (source / "workload.txt").write_text("frozen circuit\n")
    (source / "binary.dat").write_bytes(bytes(range(256)))
    run(["git", "add", "."], source)
    run(["git", "commit", "-m", "frozen"], source)
    sha = run(["git", "rev-parse", "HEAD"], source).stdout.strip()
    env["GITHUB_SHA"] = sha
    run(["bash", "-eo", "pipefail", "-c", pack], source)
    assert (temporary / "output").read_text().strip() == "artifact-key=123-1"
    env["GITHUB_RUN_ATTEMPT"] = "2"
    for _ in range(2):
        run(["bash", "-eo", "pipefail", "-c", restore], target)
        restored = target / "capacity-series-source"
        assert run(["git", "rev-parse", "HEAD"], restored).stdout.strip() == sha
        assert (restored / "binary.dat").read_bytes() == bytes(range(256))
        assert (restored / "workload.txt").read_text() == "frozen circuit\n"
        (restored / "workload.txt").write_text("dirty\n")
    # A new campaign reuses a detached checkout. Its previous HEAD has
    # parents absent from both of the single-revision source packs.
    (source / "workload.txt").write_text("next circuit\n")
    run(["git", "commit", "-am", "next"], source)
    env["GITHUB_SHA"] = run(["git", "rev-parse", "HEAD"], source).stdout.strip()
    env["RUNNER_TEMP"] = str(tmp_path / "next-artifact")
    Path(env["RUNNER_TEMP"]).mkdir()
    run(["bash", "-eo", "pipefail", "-c", pack], source)
    shallow = restored / ".git" / "shallow"
    if inherited_index:
        # Simulate a previous interrupted restore losing the old boundary.
        shallow.write_text("")
    run(["bash", "-eo", "pipefail", "-c", restore], target)
    assert sorted(shallow.read_text().splitlines()) == sorted([sha, env["GITHUB_SHA"]])
    assert (
        run(["git", "rev-parse", "HEAD"], restored).stdout.strip() == env["GITHUB_SHA"]
    )
    assert (restored / "workload.txt").read_text() == "next circuit\n"
    assert not run(["git", "status", "--porcelain"], restored).stdout
    temporary = Path(env["RUNNER_TEMP"])
    (temporary / "mps-source/source.sha").write_text("0" * 40 + "\n")
    assert (
        run(["bash", "-eo", "pipefail", "-c", restore], target, False).returncode != 0
    )
    # A fresh consumer must recover both trees from the paired artifact alone.
    env.update(TRAINING_PROFILE="exact-paired", PAIRED_CONTROL=sha)
    env["RUNNER_TEMP"] = str(tmp_path / "paired-artifact")
    Path(env["RUNNER_TEMP"]).mkdir()
    run(["bash", "-eo", "pipefail", "-c", pack], source)
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    run(["bash", "-eo", "pipefail", "-c", restore], fresh)
    paired = fresh / "capacity-series-source"
    for revision, expected in [
        (sha, "frozen circuit"),
        (env["GITHUB_SHA"], "next circuit"),
    ]:
        assert (
            run(["git", "show", revision + ":workload.txt"], paired).stdout.strip()
            == expected
        )
        assert (
            "workload.txt"
            in run(
                ["git", "rev-list", "--objects", "--no-walk", revision], paired
            ).stdout
        )

    for invalid in ("HEAD~1", env["GITHUB_SHA"], "f" * 40):
        env["RUNNER_TEMP"] = str(tmp_path / ("reject-" + invalid))
        Path(env["RUNNER_TEMP"]).mkdir()
        env["PAIRED_CONTROL"] = invalid
        assert (
            run(["bash", "-eo", "pipefail", "-c", pack], source, False).returncode != 0
        )
    if inherited_index:
        assert runner_index.read_bytes() == index_bytes


@pytest.mark.parametrize("world", [1, 2, 4, 8, 16])
def test_series_commands_keep_the_same_frozen_manifest(world: int) -> None:
    source, output = Path("/nfs/fq-mps-capacity-test"), Path("/nfs/test-out")
    nodes = 2 if world == 16 else 1
    for node in range(nodes):
        command = series.point_command(
            world, node, source, output, "10.1.15.172", 29640
        )
        assert command[command.index("--nproc-per-node") + 1] == str(min(world, 8))
        assert command[command.index("--nnodes") + 1] == str(nodes)
        assert command[command.index("--release-manifest") + 1] == str(
            source / "benchmarks/manifests/mps_release_v1.json"
        )
        assert command[command.index("--role") + 1] == "capacity-series-point"
        assert "--bond-dimension" not in command


def test_transport_is_checked_at_the_full_topology_before_capacity() -> None:
    command = series.point_command(
        16,
        1,
        Path("/nfs/fq-mps-capacity-test"),
        Path("/nfs/test-out"),
        "10.1.15.172",
        29640,
        transport_check=True,
    )
    assert command[command.index("--nnodes") + 1] == "2"
    assert command[command.index("--nproc-per-node") + 1] == "8"
    assert command[-2:] == ["--backend", "nccl"]
    assert command[-3].endswith("tests/distributed/mps_training_runtime.py")
    assert "--role" not in command


def test_cleanup_refuses_a_reused_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "worker.pid"
    pid_file.write_text(json.dumps({"pid": 12345, "start_time": "older"}))
    monkeypatch.setattr(series, "_start_time", lambda pid: "newer")

    def must_not_signal(pid: int, sig: int) -> None:
        pytest.fail("cleanup must not signal a process whose start time changed")

    monkeypatch.setattr(series.os, "killpg", must_not_signal)
    with pytest.raises(RuntimeError, match="identity changed"):
        series.stop_worker(pid_file)


def test_cleanup_of_an_exited_worker_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "worker.pid"
    pid_file.write_text(json.dumps({"pid": 12345, "start_time": "old"}))

    def exited(pid: int) -> str:
        raise FileNotFoundError

    monkeypatch.setattr(series, "_start_time", exited)
    series.stop_worker(pid_file)
    series.stop_worker(pid_file)
    assert not pid_file.exists()


@pytest.mark.parametrize("matches", [True, False])
def test_staging_checks_revision_before_compilation(tmp_path, monkeypatch, matches):
    calls = []
    revision = "a" * 40

    def run(command, *, cwd=None, timeout=60):
        calls.append((command, cwd, timeout))
        if command[:2] == ["git", "rev-parse"]:
            return revision if matches else "b" * 40
        return ""

    monkeypatch.setattr(series, "_run", run)
    if matches:
        series._checkout_staged_source(tmp_path, revision)
        assert "compileall" in calls[-1][0] and calls[-1][2] == 600
    else:
        with pytest.raises(RuntimeError, match="revision mismatch"):
            series._checkout_staged_source(tmp_path, revision)
        assert len(calls) == 2
    assert calls[0][0][-3:] == ["checkout", "--detach", revision]
    assert calls[0][1:] == (tmp_path, 600)
    assert calls[1] == (["git", "rev-parse", "HEAD"], tmp_path, 60)


def test_staged_benchmark_import_does_not_require_an_editable_install(tmp_path):
    import sys

    root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "from flagquantum_benchmarks import contract; print(contract.__file__)",
        ],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=series._worker_pythonpath(root)),
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert (
        Path(completed.stdout.strip()).resolve()
        == root / "benchmarks/src/flagquantum_benchmarks/contract.py"
    )


def test_paired_campaign_counterbalances_each_world_and_isolates_output() -> None:
    ordinary = list(series._campaign_points(False))
    paired = list(series._campaign_points(True))
    assert paired[0] == ordinary[0] == (16, True, "")
    worlds = (1, 2, 4, 8, 16)
    assert ordinary[1:] == [(world, False, "") for world in worlds]
    assert paired[1:] == [
        (world, False, case)
        for world in worlds
        for case in ("control-1", "candidate-1", "candidate-2", "control-2")
    ]


def test_paired_identity_binds_rank_order_and_recovery(tmp_path: Path) -> None:
    path = tmp_path / "world-2.json"
    source = {"code_version": "a" * 40, "dirty": False}
    ranks = [{"device_uuid": "first"}, {"device_uuid": "second"}]
    point = dict(
        source=source,
        status="completed",
        recovery_passed=True,
        world_size=2,
        ranks=ranks,
        torch="torch",
        cuda_runtime="cuda",
        protocol_canonical_sha256="workload",
    )

    def read() -> tuple[str, ...]:
        path.write_text(json.dumps(point))
        return series._paired_identity(path, "a" * 40, 2)

    identity = read()
    ranks.reverse()
    assert read() != identity
    for bad in (
        {"recovery_passed": False},
        {"world_size": 1},
        {"source": dict(source, dirty=True)},
        {"source": dict(source, code_version="b" * 40)},
        {"ranks": [ranks[0]] * 2},
    ):
        original = point.copy()
        point.update(bad)
        with pytest.raises(ValueError, match="invalid paired"):
            read()
        point = original


@pytest.mark.parametrize("world", [1, 2, 4, 8, 16])
def test_forward_series_preserves_frozen_runner_and_transport_check(world: int) -> None:
    source, output = Path("/nfs/fq-mps-capacity-test"), Path("/nfs/test-out")
    for node in range(2 if world == 16 else 1):
        args = (world, node, source, output, "10.1.15.172", 29640)
        cmd = series.point_command(*args, forward_series=True)
        assert cmd[-3:] == [
            str(source / "benchmarks/mps_forward_strong_scaling.py"),
            "--output",
            str(output / f"world-{world}.json"),
        ]
        assert cmd[cmd.index("--node-rank") + 1] == str(node)
        assert series.point_command(
            *args, forward_series=True, transport_check=True
        ) == series.point_command(*args, transport_check=True)


@pytest.mark.parametrize("field,value", [("memory_mib", "257"), ("utilization", "1")])
def test_busy_pair_is_rechecked_before_launch(
    monkeypatch: pytest.MonkeyPatch, field: str, value: str
) -> None:
    idle = [{"memory_mib": "256", "utilization": "0"} for _ in range(8)]
    busy = [*idle[:-1], {**idle[-1], field: value}]
    clock = [0.0]

    def inventory(peer: str | None = None) -> list[dict[str, str]]:
        return busy if peer and clock[0] < 60 else idle

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(series, "_inventory", inventory)
    monkeypatch.setattr(series.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(series.time, "sleep", sleep)
    with pytest.raises(SystemExit, match="sixteen idle"):
        series._idle_pair("peer", wait_seconds=0)
    with pytest.raises(SystemExit, match="sixteen idle"):
        series._idle_pair("peer", wait_seconds=5)
    assert clock == [5.0]
    assert series._idle_pair("peer", wait_seconds=300) == [idle, idle]
    assert clock == [65.0]
    monkeypatch.setattr(series, "_inventory", lambda peer=None: idle[:-1])
    with pytest.raises(SystemExit, match="eight GPUs per host"):
        series._idle_pair("peer", wait_seconds=300)
    assert clock == [65.0]


def test_forward_install_is_confined_to_temporary_interpreter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import patch

    monkeypatch.setenv("FORWARD_PYPI_INDEX", "https://example.org/simple")
    original = os.environ.get("PIP_INDEX_URL")
    with patch.object(series.subprocess, "run") as run:
        with series._comparison_python() as python:
            folder = Path(python).parent.parent
            assert folder.is_dir()
            create, install = run.call_args_list
            assert create.args[0] == [
                series.sys.executable,
                "-m",
                "venv",
                "--system-site-packages",
                str(folder),
            ]
            assert install.args[0][:4] == [python, "-m", "pip", "install"]
            assert "--only-binary=:all:" in install.args[0]
            assert install.args[0][-1] == "cuquantum-python-cu13==26.12.0"
            assert create.kwargs["check"] and install.kwargs["check"]
            assert (
                install.kwargs["env"]["PIP_INDEX_URL"] == "https://example.org/simple"
            )
            assert os.environ.get("PIP_INDEX_URL") == original
        assert not folder.exists()


def test_comparison_timeout_keeps_completed_points_and_fails(tmp_path: Path) -> None:
    import hashlib

    point = tmp_path / "world-16.json"
    point.write_bytes(b"{}")
    digest = tmp_path / "raw-digests.json"
    digest.write_text("stale")
    with (
        pytest.raises(subprocess.TimeoutExpired),
        series._record_digests(tmp_path, "revision"),
    ):
        raise subprocess.TimeoutExpired(["pip"], 2700)
    assert json.loads(digest.read_text()) == {
        "commit": "revision",
        "sha256": {point.name: hashlib.sha256(point.read_bytes()).hexdigest()},
    }
