"""Artifact retries stay bounded, preserve inputs, and retain job ownership."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import textwrap
from itertools import pairwise, product
from pathlib import Path

import pytest
import yaml

from tools.ci.pr_ci_plan import FOCUSED_SHARDS

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
ACTION = ROOT / ".github/actions/upload-artifact/action.yml"
ATTEMPT_ACTION = ACTION.parent / "with-timeout/action.yml"
ATTEMPT_MAIN = ATTEMPT_ACTION.parent / "main.mjs"


def _steps() -> list[dict[str, object]]:
    return yaml.safe_load(ACTION.read_text())["runs"]["steps"]


@pytest.mark.parametrize(
    "failures,expected_calls,passed",
    [(0, 1, True), (1, 2, True), (2, 3, True), (3, 3, False)],
)
def test_retry_graph_stops_on_success_and_propagates_persistent_failure(
    failures: int,
    expected_calls: int,
    passed: bool,
) -> None:
    outcomes: dict[str, str] = {}
    calls = 0
    rejected = False
    for step in _steps():
        condition = step["if"]
        assert "!cancelled()" in condition
        dependency = re.search(r"steps\.([a-z]+)\.outcome == 'failure'", condition)
        if dependency and outcomes.get(dependency[1]) not in {"cancelled", "failure"}:
            continue
        calls += 1
        outcome = "failure" if calls <= failures else "success"
        outcomes[step["id"]] = outcome
        rejected |= outcome == "failure" and not step.get("continue-on-error", False)
    assert calls == expected_calls
    assert (not rejected) == passed


def test_only_uploads_are_retried_and_the_last_attempt_is_required() -> None:
    steps = _steps()
    assert len(steps) == 3
    assert all(
        step["uses"] == "./.github/actions/upload-artifact/with-timeout"
        for step in steps
    )
    assert steps[0]["if"] == "${{ !cancelled() }}"
    for previous, following in pairwise(steps):
        assert (
            following["if"]
            == "${{ !cancelled() && (steps."
            + previous["id"]
            + ".outcome == 'failure' || steps."
            + previous["id"]
            + ".outcome == 'cancelled') }}"
        )
    assert [step.get("continue-on-error", False) for step in steps] == [
        True,
        True,
        False,
    ]
    for index, step in enumerate(steps):
        # The vendored uploader's per-chunk timeout does not bound the action.
        # Three 100-second attempts and 40 seconds of finalization delay fit in
        # the callers' six minutes.
        assert step["env"]["FQ_ARTIFACT_ATTEMPT_TIMEOUT_MS"] == "100000"
        expected_retry_delay = "0" if index == 0 else "20000"
        assert step["env"].get("FQ_ARTIFACT_RETRY_DELAY_MS", "0") == (
            expected_retry_delay
        )
        assert "ACTIONS_ARTIFACT_UPLOAD_TIMEOUT_MS" not in step["env"]
        for key in (
            "name",
            "path",
            "retention-days",
            "compression-level",
            "include-hidden-files",
            "if-no-files-found",
        ):
            assert step["with"][key] == "${{ inputs." + key + " }}"
        assert step["with"]["overwrite"] == (
            "true" if index else "${{ inputs.overwrite }}"
        )
    attempt_timeout_ms = sum(
        int(step["env"]["FQ_ARTIFACT_ATTEMPT_TIMEOUT_MS"]) for step in steps
    )
    retry_delay_ms = sum(
        int(step["env"].get("FQ_ARTIFACT_RETRY_DELAY_MS", "0")) for step in steps
    )
    assert retry_delay_ms > 0
    assert attempt_timeout_ms + retry_delay_ms < 6 * 60 * 1000
    assert (
        yaml.safe_load(ACTION.read_text())["inputs"]["include-hidden-files"]["default"]
        == "false"
    )
    attempt = yaml.safe_load(ATTEMPT_ACTION.read_text())
    assert attempt["runs"] == {"using": "node20", "main": "main.mjs"}
    assert (ATTEMPT_ACTION.parent / attempt["runs"]["main"]).is_file()
    assert set(attempt["inputs"]) == {
        "name",
        "path",
        "retention-days",
        "compression-level",
        "overwrite",
        "include-hidden-files",
        "if-no-files-found",
    }
    assert set(attempt["outputs"]) == {
        "artifact-id",
        "artifact-url",
        "artifact-digest",
    }


def test_hard_timeout_kills_the_uploader_process_tree(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None or os.name == "nt":
        pytest.skip("POSIX Node.js is required for the process-tree regression")
    uploader = tmp_path / "uploader.mjs"
    parent_marker = tmp_path / "parent.pid"
    child_marker = tmp_path / "child.pid"
    uploader.write_text(textwrap.dedent(f"""\
            import {{ spawn }} from "node:child_process";
            import {{ writeFileSync }} from "node:fs";
            writeFileSync({json.dumps(str(parent_marker))}, String(process.pid));
            const child = spawn(process.execPath, ["-e", "setInterval(() => {{}}, 1000)"], {{
              stdio: "ignore",
            }});
            writeFileSync({json.dumps(str(child_marker))}, String(child.pid));
            setInterval(() => {{}}, 1000);
            """))
    output = tmp_path / "github-output"
    output.write_text("stale=true\n")
    result = subprocess.run(
        [node, str(ATTEMPT_MAIN)],
        check=False,
        env={
            **os.environ,
            "FQ_ARTIFACT_ATTEMPT_TIMEOUT_MS": "200",
            "FQ_ARTIFACT_UPLOAD_ENTRYPOINT": str(uploader),
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 124, result.stderr
    assert "exceeded 200 ms" in result.stderr
    assert output.read_text() == ""
    for marker in (parent_marker, child_marker):
        assert marker.is_file()
        pid = int(marker.read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_cancelled_upload_attempt_does_not_suppress_the_final_retry() -> None:
    steps = _steps()
    outcomes = {steps[0]["id"]: "cancelled"}

    def should_run(step: dict[str, object]) -> bool:
        condition = step["if"]
        assert isinstance(condition, str)
        dependency = re.search(r"steps\.([a-z]+)\.outcome == 'failure'", condition)
        return dependency is None or outcomes.get(dependency[1]) in {
            "cancelled",
            "failure",
        }

    assert should_run(steps[1])
    outcomes[steps[1]["id"]] = "cancelled"
    assert should_run(steps[2])


def test_skipped_upload_attempt_does_not_trigger_a_duplicate_upload() -> None:
    steps = _steps()
    outcomes = {steps[0]["id"]: "success", steps[1]["id"]: "skipped"}

    def should_run(step: dict[str, object]) -> bool:
        condition = step["if"]
        assert isinstance(condition, str)
        dependency = re.search(r"steps\.([a-z]+)\.outcome == 'failure'", condition)
        return dependency is None or outcomes.get(dependency[1]) in {
            "cancelled",
            "failure",
        }

    assert not should_run(steps[1])
    assert not should_run(steps[2])


def test_workflow_uploads_have_budgets_and_unique_names_for_every_matrix_leg() -> None:
    count = 0
    for workflow in ("ci.yml", "local-gpu.yml"):
        names: set[str] = set()
        jobs = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())[
            "jobs"
        ]
        for job_name, job in jobs.items():
            matrix = job.get("strategy", {}).get("matrix", {})
            if matrix == "${{ fromJSON(needs.coverage-plan.outputs.matrix) }}":
                matrix = {
                    "include": [
                        {
                            "shard": i,
                            "hosted-bucket": (0, 1, 2, 3, 6, 7)[i % 6],
                        }
                        for i in range(256)
                    ]
                }
            elif matrix == "${{ fromJSON(needs.plan.outputs.focused-matrix) }}":
                matrix = {
                    "include": [
                        {"shard": i + 1, "hosted-bucket": i}
                        for i in range(FOCUSED_SHARDS)
                    ]
                }
            rows = matrix.get("include") or [
                dict(zip(matrix, row, strict=True)) for row in product(*matrix.values())
            ]
            for index, row in enumerate(rows):
                for step in job["steps"]:
                    assert step.get("uses") != "actions/upload-artifact@v4"
                    if step.get("uses") != "./.github/actions/upload-artifact":
                        continue
                    expected_budget = (
                        10
                        if job_name == "ftqc-reference-plan"
                        and step.get("id")
                        in {"reference-environment", "graphviz-environment"}
                        else 6
                    )
                    assert step["timeout-minutes"] == expected_budget
                    assert not step.get("continue-on-error", False)
                    context = {
                        "github.job": job_name,
                        "github.sha": "commit",
                        "github.run_id": "run",
                        "github.run_attempt": "attempt",
                        "strategy.job-index || '0'": str(index),
                    }
                    context.update(
                        {"matrix." + key: str(value) for key, value in row.items()}
                    )
                    name = re.sub(
                        r"\$\{\{\s*(.*?)\s*\}\}",
                        lambda match, values=context: values[match[1]],
                        step["with"]["name"],
                    )
                    assert (
                        name not in names
                    ), f"{workflow}: two jobs own artifact {name}"
                    names.add(name)
                    count += 1
    assert count > 64


def test_local_upload_sdk_retains_exact_upstream_bytes_and_entry_point() -> None:
    vendor = ACTION.parent / "vendor"
    provenance = json.loads((vendor / "PROVENANCE.json").read_text())
    assert provenance["commit"] == "ea165f8d65b6e75b540449e92b4886f43607fa02"
    assert provenance["license"] == "MIT"
    assert set(provenance["files"]) == {"action.yml", "LICENSE", "dist/upload/index.js"}
    for name, expected in provenance["files"].items():
        raw = (vendor / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected["sha256"]
        assert (
            hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            == expected["git_blob"]
        )
    metadata = yaml.safe_load((vendor / "action.yml").read_text())
    assert metadata["runs"] == {"using": "node20", "main": "dist/upload/index.js"}
    assert (vendor / metadata["runs"]["main"]).is_file()
    assert "MIT License" in (vendor / "LICENSE").read_text()
