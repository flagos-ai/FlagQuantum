"""Exercise the real PR workflow runner policy with fork event payloads."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
_REPO = "flagos-ai/FlagQuantum"
_FORK = "contributor/FlagQuantum"
_HEAD = "a" * 40
_ENTRY = f"1372 {_FORK} {_HEAD}"


@pytest.mark.parametrize(
    ("event_name", "number", "repository", "revision", "allowlist", "expected"),
    [
        ("pull_request", 1372, _FORK, _HEAD, "", "github-hosted"),
        ("pull_request", 1372, _FORK, _HEAD, _ENTRY, "self-hosted"),
        (
            "pull_request",
            1372,
            _FORK,
            _HEAD,
            f"\n999 other/repo {'b' * 40}\n{_ENTRY}\n",
            "self-hosted",
        ),
        ("pull_request", 1372, _FORK, "b" * 40, _ENTRY, "github-hosted"),
        ("pull_request", 1373, _FORK, _HEAD, _ENTRY, "github-hosted"),
        ("pull_request", 1372, "other/repo", _HEAD, _ENTRY, "github-hosted"),
        ("pull_request", 1372, _FORK, _HEAD[:12], _ENTRY[:-28], "github-hosted"),
        ("pull_request", 1372, None, _HEAD, _ENTRY, "github-hosted"),
        ("pull_request", 1372, _REPO, _HEAD, "", "self-hosted"),
        ("workflow_dispatch", 1372, _FORK, _HEAD, "", "self-hosted"),
    ],
)
def test_fork_revision_requires_an_exact_approval(
    tmp_path: Path,
    event_name: str,
    number: int,
    repository: str | None,
    revision: str,
    allowlist: str,
    expected: str,
) -> None:
    jobs = yaml.load(_WORKFLOW.read_text(), Loader=yaml.BaseLoader)["jobs"]
    prepare = jobs["prepare-source"]
    step = next(item for item in prepare["steps"] if item.get("id") == "cpu-runner")
    assert prepare["runs-on"] == "ubuntu-latest"
    assert prepare["outputs"]["cpu-runner"] == "${{ steps.cpu-runner.outputs.route }}"
    assert step["env"]["FQ_APPROVED_FORK_CPU_REVISIONS"] == (
        "${{ vars.FQ_APPROVED_FORK_CPU_REVISIONS }}"
    )
    assert all(
        "prepare-source" in job["needs"]
        for job in jobs.values()
        if "outputs.cpu-runner" in str(job.get("runs-on"))
    )

    event = tmp_path / "event.json"
    event.write_text(
        json.dumps(
            {
                "pull_request": {
                    "number": number,
                    "head": {
                        "repo": {"full_name": repository} if repository else None,
                        "sha": revision,
                    },
                },
            }
        )
    )
    output = tmp_path / "output"
    environment = dict(
        os.environ,
        GITHUB_EVENT_NAME=event_name,
        GITHUB_EVENT_PATH=str(event),
        GITHUB_REPOSITORY=_REPO,
        GITHUB_OUTPUT=str(output),
        FQ_APPROVED_FORK_CPU_REVISIONS=allowlist,
    )
    subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        env=environment,
        check=True,
        timeout=15,
        capture_output=True,
        text=True,
    )
    assert output.read_text() == f"route={expected}\n"
