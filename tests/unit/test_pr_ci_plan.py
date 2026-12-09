import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tools.ci import pr_ci_plan
from tools.ci.pr_ci_plan import select_jobs, workflow_jobs

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
JOBS = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]


@pytest.mark.parametrize("paths", [["README.md"], ["docs/api-changes/proposal.md"]])
def test_prose_does_not_allocate_computational_tests(paths: list[str]) -> None:
    assert select_jobs(paths) == {"prepare-source", "quality-style"}


def test_local_change_keeps_core_validation_without_full_matrices() -> None:
    selected = select_jobs(["flagquantum/algorithms/example.py"])
    assert {"cpu-core-3-12-tests", "cpu-runtime", "package-installed"} <= selected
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
        "tests/test_unclassified.py",
    ],
)
def test_unknown_and_infrastructure_changes_fail_closed(path: str) -> None:
    assert select_jobs([path]) == workflow_jobs()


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
    assert select_jobs(["README.md"], full=True) == workflow_jobs()
    assert set(JOBS["ci-complete"]["needs"]) == set(JOBS) - {"ci-complete"}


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
    assert {"cpu-runtime", "distributed-cpu"} <= selected


def test_every_conditional_job_uses_plan_and_aggregate() -> None:
    for name, job in JOBS.items():
        if name != "ci-complete":
            assert name in JOBS["ci-complete"]["needs"]
        if name in {"plan", "pre-commit", "ci-complete"}:
            continue
        assert "plan.outputs.jobs" in job.get("if", ""), name
