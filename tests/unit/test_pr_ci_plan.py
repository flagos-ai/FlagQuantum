import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tools.ci import pr_ci_plan
from tools.ci.pr_ci_plan import expanded_jobs, select_gpu, select_jobs

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
JOBS = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]


@pytest.mark.parametrize("paths", [["README.md"], ["docs/api-changes/proposal.md"]])
def test_prose_does_not_allocate_computational_tests(paths: list[str]) -> None:
    assert select_jobs(paths) == {"prepare-source", "quality-style"}


def test_local_change_keeps_core_validation_without_full_matrices() -> None:
    selected = select_jobs(["flagquantum/algorithms/example.py"])
    assert {"pr-focused-tests", "package"} <= selected
    assert (
        not {
            "coverage",
            "coverage-shard",
            "cpu-core-integration-tests",
            "release-wheel-platform",
            "dependency-bounds",
        }
        & selected
    )


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/ci.yml",
        "pyproject.toml",
        "tools/ci/pr_ci_plan.py",
        "unknown/file.py",
        "docs/example.py",
        "tests/fixtures/shared.json",
    ],
)
def test_unknown_and_infrastructure_changes_fail_closed(path: str) -> None:
    assert select_jobs([path]) == expanded_jobs()


def test_shared_core_expands_to_downstream_consumers() -> None:
    selected = select_jobs(["flagquantum/core/ir/program.py"])
    assert {
        "distributed-cpu",
        "jax-optional",
        "qiskit-compat",
        "ftqc-reference",
        "graphviz-render",
        "cpu-runtime",
    } <= selected


def test_runtime_change_keeps_native_regressions_without_unrelated_references() -> None:
    selected = select_jobs(["flagquantum/runtime/executors/local.py"])
    assert {"pr-focused-tests", "package"} <= selected
    assert "cpu-runtime" not in selected
    assert (
        not {"qiskit-compat", "azure-optional", "ftqc-reference", "graphviz-render"}
        & selected
    )


@pytest.mark.parametrize("gpu", [False, True])
def test_full_suite_label_expands_without_fetching_changed_paths(
    gpu: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps({"pull_request": {"labels": [{"name": "ci:run-full-test-suite"}]}})
    )
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(sys, "argv", ["pr_ci_plan.py", *(["--gpu"] if gpu else [])])
    pr_ci_plan.main()
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    if gpu:
        assert values == {"gpu": "true"}
    else:
        assert values["full"] == "true"
        assert set(json.loads(values["jobs"])) == expanded_jobs()


@pytest.mark.parametrize(
    "event_name,schedule",
    [
        ("schedule", pr_ci_plan.DAILY_CPU_SCHEDULE),
        ("schedule", pr_ci_plan.WEEKLY_SCHEDULE),
        ("workflow_dispatch", None),
    ],
)
def test_daily_cpu_weekly_and_manual_plans(
    event_name: str,
    schedule: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "output"
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"schedule": schedule}))
    monkeypatch.setenv("GITHUB_EVENT_NAME", event_name)
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(sys, "argv", ["pr_ci_plan.py"])
    pr_ci_plan.main()
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    daily = schedule == pr_ci_plan.DAILY_CPU_SCHEDULE
    assert set(json.loads(values["jobs"])) == (
        pr_ci_plan.DAILY_CPU_JOBS if daily else expanded_jobs()
    )
    assert values["full"] == str(not daily).lower()


@pytest.mark.parametrize("label,expected", [("gpu", True), ("unrelated", False)])
def test_gpu_label_and_docs_scope_control_hardware_admission(
    label: str, expected: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"labels": [{"name": label}]}}))
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(sys, "argv", ["pr_ci_plan.py", "--gpu"])
    monkeypatch.setattr(pr_ci_plan, "changed_paths", lambda event: ["README.md"])
    pr_ci_plan.main()
    assert output.read_text() == f"gpu={str(expected).lower()}\n"


@pytest.mark.parametrize(
    "paths",
    [
        [],
        ["README.md"],
        ["flagquantum/drawer/svg.py"],
        ["flagquantum/core/ir/program.py"],
        ["flagquantum/ecosystem/qiskit/adapter.py"],
        ["pyproject.toml"],
    ],
)
def test_selected_jobs_have_all_prerequisites_selected(paths: list[str]) -> None:
    selected = select_jobs(paths)
    for name in selected:
        needs = JOBS[name].get("needs", [])
        if isinstance(needs, str):
            needs = [needs]
        assert set(needs) <= selected | {"plan"}, name


@pytest.mark.parametrize("result", ["failure", "cancelled", "skipped", "missing"])
def test_gate_rejects_unsuccessful_selected_checks(result: str) -> None:
    selected = select_jobs(["README.md"])
    needs = {
        name: {
            "result": (
                "success" if name in selected | {"plan", "pre-commit"} else "skipped"
            )
        }
        for name in JOBS
        if name != "ci-complete"
    }
    if result == "missing":
        del needs["quality-style"]
    else:
        needs["quality-style"]["result"] = result
    assert run_gate(selected, needs) != 0


def run_gate(selected: set[str], needs: dict) -> int:
    script = (
        JOBS["ci-complete"]["steps"][0]["run"].split("\n", 1)[1].rsplit("PYTHON", 1)[0]
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        env={
            **os.environ,
            "SELECTED_JOBS": json.dumps(sorted(selected)),
            "NEEDS_JSON": json.dumps(needs),
        },
        capture_output=True,
        timeout=10,
    ).returncode


def test_gate_accepts_only_intentionally_skipped_checks() -> None:
    selected = select_jobs(["README.md"])
    needs = {
        name: {
            "result": (
                "success" if name in selected | {"plan", "pre-commit"} else "skipped"
            )
        }
        for name in JOBS
        if name != "ci-complete"
    }
    assert run_gate(selected, needs) == 0
    needs["coverage"]["result"] = "failure"
    assert run_gate(selected, needs) != 0


def test_manual_and_scheduled_validation_keep_every_job() -> None:
    assert select_jobs(["README.md"], full=True) == expanded_jobs()
    assert set(JOBS["ci-complete"]["needs"]) == set(JOBS) - {"ci-complete"}


@pytest.mark.parametrize(
    "path",
    [
        "flagquantum/simulation/statevector/torch/engine.py",
        "flagquantum/runtime/executors/cuda_executor.py",
        "tests/distributed/test_mps_reverse.py",
        "tests/benchmark_contract/test_module_ir_cuda.py",
        "pyproject.toml",
    ],
)
def test_accelerator_changes_select_hardware_regressions(path: str) -> None:
    assert select_gpu([path])


@pytest.mark.parametrize(
    "path", ["README.md", "docs/guides/quickstart.md", "tests/unit/test_pauli.py"]
)
def test_non_accelerator_changes_skip_hardware_regressions(path: str) -> None:
    assert not select_gpu([path])


def test_changed_paths_reads_all_pages_and_checks_revision(monkeypatch) -> None:
    event = {
        "pull_request": {
            "number": 17,
            "changed_files": 2,
            "base": {"sha": "base-sha"},
            "head": {"sha": "head-sha"},
        }
    }
    monkeypatch.setenv("GITHUB_API_URL", "https://api.example")
    monkeypatch.setenv("GITHUB_REPOSITORY", "flagos-ai/FlagQuantum")
    monkeypatch.setenv("GH_TOKEN", "read-only-token")
    calls: list[str] = []

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    def fake_open(request, timeout):
        assert timeout == 15
        calls.append(request.full_url)
        if request.full_url.endswith("/pulls/17"):
            return Response(
                b'{"changed_files":2,"base":{"sha":"base-sha"},"head":{"sha":"head-sha"}}'
            )
        if request.full_url.endswith("/files?per_page=100&page=1"):
            return Response(
                b'[{"filename":"README.md"},{"filename":"flagquantum/new.py",'
                b'"previous_filename":"flagquantum/old.py"}]'
            )
        raise AssertionError(request.full_url)

    monkeypatch.setattr(pr_ci_plan, "urlopen", fake_open)
    assert pr_ci_plan.changed_paths(event) == [
        "README.md",
        "flagquantum/new.py",
        "flagquantum/old.py",
    ]
    assert len(calls) == 3


def test_changed_paths_rejects_revision_race(monkeypatch) -> None:
    event = {
        "pull_request": {
            "number": 17,
            "changed_files": 1,
            "base": {"sha": "base-sha"},
            "head": {"sha": "head-sha"},
        }
    }
    monkeypatch.setenv("GITHUB_API_URL", "https://api.example")
    monkeypatch.setenv("GITHUB_REPOSITORY", "flagos-ai/FlagQuantum")
    monkeypatch.setenv("GH_TOKEN", "read-only-token")
    revisions = iter((b"head-sha", b"new-head-sha"))

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    def fake_open(_request, timeout):
        assert timeout == 15
        if "/files?" in _request.full_url:
            return Response(b'[{"filename":"README.md"}]')
        head = next(revisions)
        return Response(
            b'{"changed_files":1,"base":{"sha":"base-sha"},"head":{"sha":"'
            + head
            + b'"}}'
        )

    monkeypatch.setattr(pr_ci_plan, "urlopen", fake_open)
    with pytest.raises(ValueError, match="revision changed"):
        pr_ci_plan.changed_paths(event)


def test_benchmark_changes_add_runtime_and_distributed_validation() -> None:
    selected = select_jobs(["benchmarks/audit_results.py"])
    assert {"pr-focused-tests", "distributed-cpu"} <= selected


def test_every_conditional_job_uses_plan_and_aggregate() -> None:
    for name, job in JOBS.items():
        if name != "ci-complete":
            assert name in JOBS["ci-complete"]["needs"]
        if name in {"plan", "pre-commit", "ci-complete"}:
            continue
        assert "plan.outputs.jobs" in job.get("if", ""), name


def test_jax_route_fix_keeps_scope_and_exact_changed_api_contract() -> None:
    paths = [
        "flagquantum/compute/local/registry.py",
        "flagquantum/runtime/execution_plan_contract.py",
        "flagquantum/runtime/executors/jax/statevector/local.py",
        "tests/api_contract/test_simulation_routes.py",
        "tests/unit/test_platform_runtime.py",
    ]
    jobs = select_jobs(paths)
    assert {"pr-focused-tests", "jax-optional", "distributed-cpu"} <= jobs
    assert not {"azure-optional", "cpu-runtime", "coverage", "package-installed"} & jobs
    assert select_gpu(paths)
    rows = pr_ci_plan.focused_matrix(paths)["include"]
    files = [file for row in rows for file in row["files"]]
    assert len(files) == len(set(files))
    assert set(pr_ci_plan.EXECUTION_TESTS) <= set(files)
    assert "tests/unit/test_platform_runtime.py" in files
    assert len(rows) <= pr_ci_plan.FOCUSED_SHARDS
    assert all(row["locked"] for row in rows)


def test_focused_qiskit_file_uses_a_shard_with_online_sdk_installation() -> None:
    changed = "tests/test_qiskit_interop.py"
    rows = pr_ci_plan.focused_matrix([changed])["include"]
    assert any(changed in row["files"] and not row["locked"] for row in rows)
    assert any(row["locked"] for row in rows)


def test_focused_matrix_reads_committed_paths_from_plan_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commit = "a" * 40
    manifest = tmp_path / "tree.json"
    changed = "tests/unit/test_only_in_commit_manifest.py"
    manifest.write_text(
        json.dumps({"commit": commit, "tree": "b" * 40, "paths": [changed]})
    )
    monkeypatch.setenv("GITHUB_SHA", commit)
    monkeypatch.setenv("FQ_CI_PLAN_TREE_MANIFEST", str(manifest))
    rows = pr_ci_plan.focused_matrix([changed])["include"]
    assert sum(changed in row["files"] for row in rows) == 1

    manifest.write_text(
        json.dumps({"commit": "c" * 40, "tree": "b" * 40, "paths": [changed]})
    )
    with pytest.raises(ValueError, match="does not match this commit"):
        pr_ci_plan.focused_matrix([changed])


def test_algorithm_examples_use_hosted_capacity_without_moving_locked_tests() -> None:
    rows = pr_ci_plan.focused_matrix(
        ["flagquantum/algorithms/chemistry/sparse/controlled_select.py"]
    )["include"]
    online = [row for row in rows if not row["locked"]]
    assert any("tests/test_algorithm_examples.py" in row["files"] for row in online)
    assert any(row["locked"] for row in rows)
    job = JOBS[pr_ci_plan.FOCUSED_JOB]
    guard = "matrix.locked && needs.prepare-source.outputs.cpu-runner == 'self-hosted'"
    assert guard in job["runs-on"]
    assert guard in job["concurrency"]["group"]


def test_ordinary_budget_counts_matrix_children() -> None:
    # The selected jobs of any ordinary plan can only use these matrix jobs.
    for name, expected in pr_ci_plan.PR_MATRIX_SIZES.items():
        matrix = JOBS[name]["strategy"]["matrix"]
        if name == pr_ci_plan.FOCUSED_JOB:
            assert "focused-matrix" in matrix
            assert expected == pr_ci_plan.FOCUSED_SHARDS
        else:
            dimensions = matrix.get("include")
            if dimensions is None:
                assert len(matrix) == 1
                dimensions = next(iter(matrix.values()))
            assert len(dimensions) == expected

    gpu_jobs = 4 + 6 * 3  # controller jobs, plus up to three attempts per lane
    openfermion = yaml.safe_load(
        (ROOT / ".github/workflows/openfermion-interop.yml").read_text()
    )["jobs"]["operator-conversion"]["strategy"]["matrix"]["python"]
    assert pr_ci_plan.PR_CI_JOB_LIMIT + gpu_jobs + len(openfermion) + 1 == 50

    all_specialists = ["flagquantum/ecosystem/registry.py", "benchmarks/scaling.py"]
    assert select_jobs(all_specialists) == expanded_jobs()


@pytest.mark.parametrize(
    "path",
    [
        "flagquantum/runtime/unified.py",
        "flagquantum/experimental/workflows.py",
        "flagquantum/qec/decoders/_ai/joint_osd.py",
        "examples/training/_probe_history.py",
        "examples/training/placement_gate.py",
        "examples/training/placement_benchmark.py",
        "flagquantum/runtime/_placement_policy.py",
    ],
)
def test_workflow_changes_select_cpu_and_qec(path: str) -> None:
    jobs = select_jobs([path])
    assert {
        "package-qec-installed",
        "distributed-cpu-shard",
        "pr-focused-tests",
    } <= jobs
    assert jobs != expanded_jobs()
    files = [
        name
        for shard in pr_ci_plan.focused_matrix([path])["include"]
        for name in shard["files"]
    ]
    assert files.count("tests/integration/test_workflow_contract.py") == 1
    assert "tests/integration/test_sparse_runtime.py" in files
    assert files.count("tests/integration/test_placement_gate.py") == 1
