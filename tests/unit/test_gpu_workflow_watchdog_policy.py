import json
import sys
from pathlib import Path

import pytest
import yaml

from tools.ci.run_with_watchdog import run
from tools.ci.validate_required_checks import _produced_checks, unproduced_checks
from tools.ci.validate_required_checks import main as validate_checks

pytestmark = pytest.mark.unit


def test_required_check_and_watchdog_policy_are_valid():
    assert validate_checks() == 0
    root = Path(__file__).resolve().parents[2]
    for workflow in ("local-gpu.yml", "scheduled-hardware.yml"):
        assert (
            "run_with_watchdog.py"
            in (root / ".github/workflows" / workflow).read_text()
        )


def test_every_required_check_is_one_a_workflow_job_produces():
    """A required name nobody reports is an `Expected` check that blocks `main`.

    The aggregate name is enforced on `main`, so a name no job produces never
    reports and nothing can merge. The reverse also matters: a name that no
    longer matches what a job reports stops gating silently.
    """

    root = Path(__file__).resolve().parents[2]
    assert unproduced_checks(root) == []


def test_a_required_check_no_job_produces_is_reported(tmp_path):
    """The gate names the offending check instead of merging nothing."""

    root = Path(__file__).resolve().parents[2]
    contract = json.loads((root / ".github/required-checks.json").read_text())
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "ci.yml").write_text(
        "name: CI\non: push\njobs:\n  quality:\n"
        "    runs-on: ubuntu-latest\n    steps:\n      - run: true\n"
    )
    (tmp_path / ".github" / "required-checks.json").write_text(json.dumps(contract))
    assert unproduced_checks(tmp_path) == sorted(set(contract["checks"]) - {"quality"})


def test_the_required_names_are_names_github_actually_reports():
    """The contract holds check-run names, not a readable path to a job.

    The nineteen names below are the check runs GitHub reported on the head
    commit of pull request #597 (`f29fa40a`, 2026-10-08), read back from the
    commit's check runs rather than written from the workflow. Branch protection
    was first pointed at the `"<workflow> / <job>"` spelling of these eight names
    and the pull request stayed `blocked` with all nineteen `success`, because no
    check run is ever reported under that spelling. Pinning the observed names
    here is what stops that mistake from being made again: a context that is not
    in this set is a context GitHub will never satisfy.
    """

    observed = {
        "CI complete",
        "azure-optional",
        "braket-optional",
        "cirq-optional",
        "coverage",
        "cpu-core (3.10)",
        "cpu-core (3.11)",
        "cpu-core (3.12)",
        "cudaq-optional",
        "dependency-bounds (3.10, torch>=2.13,<2.14)",
        "dependency-bounds (3.12, torch>=2.13,<2.14)",
        "distributed-cpu",
        "jax-optional",
        "package",
        "pennylane-optional",
        "pre-commit",
        "qiskit-optional",
        "quality",
        "supply-chain",
        "triton-optional",
    }
    root = Path(__file__).resolve().parents[2]
    contract = json.loads((root / ".github/required-checks.json").read_text())
    assert set(contract["checks"]) <= observed
    assert observed <= _produced_checks(root)


def test_matrix_check_names_are_derived_the_way_github_names_them():
    """A matrix check name comes from the matrix, and both matrix forms count.

    GitHub joins the values of the matrix keys with `, ` in declaration order,
    so `cpu-core` over one interpreter is `cpu-core (3.10)`, and an `include:`
    entry contributes its values in that entry's order. A renamed interpreter
    must change the check name rather than leave a required name unreported.
    """

    root = Path(__file__).resolve().parents[2]
    produced = _produced_checks(root)
    assert "cpu-core (3.10)" in produced
    assert "cpu-core (3.12)" in produced
    assert "dependency-bounds (3.10, torch>=2.13,<2.14)" in produced
    assert "dependency-bounds (3.12, torch>=2.13,<2.14)" in produced
    document = yaml.safe_load(
        (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    )
    assert "strategy" not in document["jobs"]["coverage"]


def test_a_job_named_by_an_expression_is_refused(tmp_path):
    """A name this gate cannot resolve is refused, not guessed.

    GitHub interpolates a job's `name:` and reports the result, so a required
    check named after one cannot be verified from the document. Refusing is the
    only honest answer: the alternative is a passing gate over a name that may
    never be reported.
    """

    root = Path(__file__).resolve().parents[2]
    contract = json.loads((root / ".github/required-checks.json").read_text())
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "ci.yml").write_text(
        "name: CI\non: push\njobs:\n  quality:\n"
        "    name: quality ${{ matrix.python }}\n"
        "    runs-on: ubuntu-latest\n    steps:\n      - run: true\n"
    )
    (tmp_path / ".github" / "required-checks.json").write_text(json.dumps(contract))
    with pytest.raises(SystemExit, match="interpolated"):
        _produced_checks(tmp_path)


def test_automatic_gpu_workflows_fail_closed_and_bound_long_commands():
    root = Path(__file__).resolve().parents[2]
    local = (root / ".github/workflows/local-gpu.yml").read_text()
    scheduled = (root / ".github/workflows/scheduled-hardware.yml").read_text()
    trigger = local.split("jobs:", 1)[0]
    assert "workflow_dispatch:" in trigger
    events = yaml.safe_load(trigger)[True]
    assert set(events) == {"pull_request", "workflow_dispatch", "schedule"}
    assert events["schedule"] == [{"cron": "30 19 * * 1"}]
    jobs = yaml.safe_load(local)["jobs"]
    assert jobs["plan"]["if"] == "github.event_name == 'pull_request'"
    assert jobs["prepare-source"]["needs"] == "plan"
    assert jobs["prepare-source"]["if"] == (
        "${{ !cancelled() && (github.event_name != 'pull_request' || "
        "needs.plan.outputs.gpu == 'true') && "
        "!(inputs.source_artifact_key && (inputs.worker == 'cuda' || inputs.worker == 'cuda-pair')) }}"
    )
    # A skipped planner otherwise propagates through the successful publisher.
    gpu_workers = {"one-gpu-local", "two-gpu-distributed-required"}
    for name, job in jobs.items():
        if job.get("needs") == "prepare-source":
            assert "!cancelled()" in job["if"]
            assert "needs.prepare-source.result == 'success'" in job["if"]
            if name in gpu_workers:
                assert "needs.prepare-source.result == 'skipped'" in job["if"]
                for step in job["steps"]:
                    if (
                        step.get("uses")
                        == "actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333"
                    ):
                        assert (
                            step["with"]["run-id"]
                            == "${{ steps.source-stage.outputs.artifact-run }}"
                        )
                        assert step["with"]["digest-mismatch"] == "error"
    for controller in ("dispatch-single", "dispatch-pair"):
        restore, dispatch, receipt = jobs[controller]["steps"]
        assert restore["id"] == "restore-dispatcher"
        assert "tools/ci/runner_dispatch.py" in restore["run"]
        assert "Git blob SHA" in restore["run"]
        assert not any(step.get("uses") for step in jobs[controller]["steps"])
        assert "steps.restore-dispatcher.outputs.path" in dispatch["run"]
        assert receipt["if"] == "always()"
        assert "runner-attempts-*.json" in receipt["run"]
    assert local.count("run_with_watchdog.py") >= 10
    assert scheduled.count("run_with_watchdog.py") >= 8
    scale_lane = scheduled.split("local-scale-scheduled:", 1)[1]
    assert "set -o pipefail" in scale_lane


def test_watchdog_preserves_diagnostics_and_terminates_stall(tmp_path):
    diagnostics = tmp_path / "diagnostics"
    code = run(
        [
            "--phase",
            "collective",
            "--stall-seconds",
            "0.2",
            "--timeout-seconds",
            "2",
            "--diagnostics",
            str(diagnostics),
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(5)",
        ]
    )
    assert code == 124
    payload = json.loads((diagnostics / "watchdog.json").read_text())
    assert payload["phase"] == "collective"
    assert payload["reason"] == "no_progress_timeout"
    assert payload["cleanup_required"] is True
    assert (diagnostics / "processes.log").exists()
    assert (diagnostics / "rank-stacks.log").exists()
