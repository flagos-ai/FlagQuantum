"""Exercise the real workflow policy before it runs any fork source."""

from __future__ import annotations

import io
import json
from pathlib import Path
from urllib import error, request

import pytest
import yaml

pytestmark = pytest.mark.unit

_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
_REPO = "flagos-ai/FlagQuantum"
_FORK = "contributor/FlagQuantum"
_HEAD = "a" * 40
_TAG = f"ci-approved-fork/1372/{_FORK}/{_HEAD}"
_APPROVAL = {"ref": f"refs/tags/{_TAG}", "object": {"type": "commit", "sha": _HEAD}}


@pytest.mark.parametrize(
    ("event_name", "number", "repository", "revision", "approval", "expected"),
    [
        ("pull_request", 1372, _FORK, _HEAD, _APPROVAL, "self-hosted"),
        ("pull_request", 1372, _FORK, _HEAD, 404, "github-hosted"),
        ("pull_request", 1372, _FORK, _HEAD, 403, "github-hosted"),
        ("pull_request", 1372, _FORK, _HEAD, TimeoutError, "github-hosted"),
        ("pull_request", 1372, _FORK, _HEAD, "{", "github-hosted"),
        ("pull_request", 1372, _FORK, _HEAD, [], "github-hosted"),
        (
            "pull_request",
            1372,
            _FORK,
            _HEAD,
            {**_APPROVAL, "object": {"type": "commit", "sha": "b" * 40}},
            "github-hosted",
        ),
        (
            "pull_request",
            1372,
            _FORK,
            _HEAD,
            {**_APPROVAL, "object": {"type": "tag", "sha": _HEAD}},
            "github-hosted",
        ),
        ("pull_request", 1372, _FORK, "b" * 40, _APPROVAL, "github-hosted"),
        ("pull_request", 1373, _FORK, _HEAD, _APPROVAL, "github-hosted"),
        ("pull_request", 1372, "other/repo", _HEAD, _APPROVAL, "github-hosted"),
        ("pull_request", 1372, _FORK, _HEAD[:12], None, "github-hosted"),
        ("pull_request", 1372, None, _HEAD, None, "github-hosted"),
        ("pull_request", 1372, _REPO, _HEAD, None, "self-hosted"),
        ("workflow_dispatch", 1372, _FORK, _HEAD, None, "self-hosted"),
    ],
)
def test_fork_revision_requires_an_exact_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    event_name: str,
    number: int,
    repository: str | None,
    revision: str,
    approval: object,
    expected: str,
) -> None:
    jobs = yaml.load(_WORKFLOW.read_text(), Loader=yaml.BaseLoader)["jobs"]
    prepare = jobs["prepare-source"]
    step = next(item for item in prepare["steps"] if item.get("id") == "cpu-runner")
    assert prepare["runs-on"] == "ubuntu-latest"
    assert prepare["permissions"] == {"contents": "read", "actions": "read"}
    assert prepare["outputs"]["cpu-runner"] == "${{ steps.cpu-runner.outputs.route }}"
    assert step["env"] == {"GH_TOKEN": "${{ github.token }}"}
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
    monkeypatch.setenv("GITHUB_EVENT_NAME", event_name)
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_REPOSITORY", _REPO)
    monkeypatch.setenv("GITHUB_API_URL", "https://api.github.com")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GH_TOKEN", "test-token")

    looked_up = []

    def get_ref(query: request.Request, timeout: int) -> io.StringIO:
        looked_up.append(query.full_url)
        assert timeout == 10
        assert query.get_header("Authorization") == "Bearer test-token"
        if isinstance(approval, int):
            raise error.HTTPError(query.full_url, approval, "test", None, None)
        if approval is TimeoutError:
            raise TimeoutError
        return io.StringIO(
            approval if isinstance(approval, str) else json.dumps(approval)
        )

    monkeypatch.setattr(request, "urlopen", get_ref)
    first, *script, last = step["run"].strip().splitlines()
    assert first == "python3 - <<'PYTHON'"
    assert last == "PYTHON"
    exec(compile("\n".join(script), str(_WORKFLOW), "exec"), {})

    if approval is None:
        assert not looked_up
    else:
        assert looked_up == [
            f"https://api.github.com/repos/{_REPO}/git/ref/tags/"
            f"ci-approved-fork/{number}/{repository}/{revision}"
        ]
    assert output.read_text() == f"route={expected}\n"
