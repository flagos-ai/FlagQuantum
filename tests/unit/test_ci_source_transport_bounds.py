"""Source retries stay bounded, isolated and subject to the original verification."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("workflow", ["ci.yml", "local-gpu.yml"])
@pytest.mark.parametrize(
    "fault,attempts,error",
    [
        ("transient", 2, None),
        ("unavailable", 3, URLError),
        ("server", 2, None),
        ("forbidden", 1, HTTPError),
        ("corrupt", 1, ValueError),
    ],
)
def test_actual_helper_bootstrap_retries_transport_and_verifies_bytes(
    workflow: str,
    fault: str,
    attempts: int,
    error: type[Exception] | None,
    tmp_path: Path,
) -> None:
    script = next(
        step["run"]
        for steps in _steps(workflow)
        for step in steps
        if step.get("id") == "source-incremental-retry"
    )
    save_step = (
        "with tempfile.NamedTemporaryFile"
        if workflow == "ci.yml"
        else "with tempfile.TemporaryDirectory"
    )
    bootstrap = script.split("\n", 1)[1].split(save_step, 1)[0]
    code = b"verified helper bytes\n"
    oid = hashlib.sha1(b"blob " + str(len(code)).encode() + b"\0" + code).hexdigest()
    payload = json.dumps(
        {
            "data": {
                "repository": {
                    "object": {
                        "text": code.decode(),
                        "oid": "0" * 40 if fault == "corrupt" else oid,
                        "byteSize": len(code),
                        "isBinary": False,
                        "isTruncated": False,
                    }
                }
            }
        }
    ).encode()
    calls = 0

    def request(*args: Any, **kwargs: Any) -> io.BytesIO:
        nonlocal calls
        calls += 1
        assert kwargs["timeout"] == 10
        if fault == "unavailable" or (fault == "transient" and calls == 1):
            raise URLError(TimeoutError("TLS handshake timeout"))
        if fault == "forbidden" or (fault == "server" and calls == 1):
            raise HTTPError(
                "https://example.test",
                403 if fault == "forbidden" else 503,
                "failure",
                {},
                None,
            )
        return io.BytesIO(payload)

    with (
        patch.dict(
            os.environ,
            {
                "GITHUB_REPOSITORY": "owner/repository",
                "GITHUB_GRAPHQL_URL": "https://example.test/graphql",
                "GITHUB_SHA": "a" * 40,
                "GH_TOKEN": "test-only",
                "FQ_CI_SOURCE_OUTPUT": str(tmp_path / "source"),
            },
        ),
        patch("urllib.request.urlopen", request),
    ):
        if error is None:
            exec(compile(bootstrap, "<workflow-bootstrap>", "exec"), {})
        else:
            with pytest.raises(error):
                exec(compile(bootstrap, "<workflow-bootstrap>", "exec"), {})
    assert calls == attempts


def _steps(workflow: str) -> list[list[dict[str, Any]]]:
    document = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())
    return [
        job.get("steps", [])
        for job in document["jobs"].values()
        if isinstance(job, dict)
    ]


@pytest.mark.parametrize("workflow,expected", [("ci.yml", 39), ("local-gpu.yml", 6)])
def test_every_source_handoff_has_one_bounded_independent_retry(
    workflow: str, expected: int
) -> None:
    count = 0
    for steps in _steps(workflow):
        ids = [step["id"] for step in steps if "id" in step]
        assert len(ids) == len(set(ids))
        for index, first in enumerate(steps):
            identifier = first.get("id", "")
            if identifier not in (
                "source-incremental-download",
                "source-full-download",
            ):
                continue
            count += 1
            role = identifier.removesuffix("-download")
            retry, promotion = steps[index + 1 : index + 3]
            assert first["uses"] == "actions/download-artifact@v8.0.2"
            assert "timeout --kill-after=5s 415s" in retry["run"]
            assert "--download-artifact" in retry["run"]
            assert first["timeout-minutes"] == (
                1 if role == "source-incremental" else 2
            )
            assert first["continue-on-error"] is True
            assert retry["timeout-minutes"] == 7
            assert not retry.get("continue-on-error", False)
            assert retry["id"] == role + "-retry"
            assert (
                retry["if"]
                == "${{ !cancelled() && steps."
                + identifier
                + ".outcome == 'failure' }}"
            )
            assert retry["env"]["FQ_CI_SOURCE_ARTIFACT"] == first["with"]["name"]
            assert first["with"]["digest-mismatch"] == "error"
            assert "Git blob SHA" in retry["run"]
            assert retry["env"]["FQ_CI_SOURCE_OUTPUT"] != first["with"]["path"]
            assert promotion["id"] == role + "-promote"
            assert (
                promotion["if"]
                == "${{ steps." + role + "-retry.outcome == 'success' }}"
            )
            assert promotion["env"]["FQ_CI_SOURCE_DIR"] == first["with"]["path"]
    assert count == expected


def _promotion(kind: str) -> str:
    script = next(
        step["run"]
        for steps in _steps("ci.yml")
        for step in steps
        if step.get("id") == f"source-{kind}-promote"
    )
    assert isinstance(script, str)
    return script


@pytest.mark.parametrize("kind", ["incremental", "full"])
@pytest.mark.parametrize("partial_exists", [False, True])
def test_successful_retry_replaces_only_the_canonical_input_directory(
    tmp_path: Path, kind: str, partial_exists: bool
) -> None:
    source = tmp_path / "source with spaces;$()"
    retry = source.with_name(source.name + f"-{kind}-retry")
    abandoned = source.with_name(source.name + f"-{kind}-abandoned")
    retry.mkdir()
    (retry / "source.sha").write_bytes(b"verified source identity\n")
    (retry / "source.pack").write_bytes(b"verified retry bytes\0\xff")
    if partial_exists:
        source.mkdir()
        (source / "source.pack").write_bytes(b"untrusted partial transfer")
        (source / "partial-only").write_bytes(b"never consumed")
    result = subprocess.run(
        ["bash", "-e", "-c", _promotion(kind)],
        env={**os.environ, "FQ_CI_SOURCE_DIR": str(source)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert set(p.name for p in source.iterdir()) == {"source.sha", "source.pack"}
    assert (source / "source.sha").read_bytes() == b"verified source identity\n"
    assert (source / "source.pack").read_bytes() == b"verified retry bytes\0\xff"
    assert not retry.exists()
    if partial_exists:
        assert (abandoned / "source.pack").read_bytes() == b"untrusted partial transfer"
        assert (abandoned / "partial-only").read_bytes() == b"never consumed"
    else:
        assert not abandoned.exists()


@pytest.mark.parametrize("kind", ["incremental", "full"])
def test_retry_does_not_overwrite_an_existing_abandoned_attempt(
    tmp_path: Path, kind: str
) -> None:
    source = tmp_path / "source"
    retry = source.with_name(source.name + f"-{kind}-retry")
    abandoned = source.with_name(source.name + f"-{kind}-abandoned")
    for directory, content in [
        (source, b"first"),
        (retry, b"retry"),
        (abandoned, b"retained"),
    ]:
        directory.mkdir()
        (directory / "source.pack").write_bytes(content)
    result = subprocess.run(
        ["bash", "-e", "-c", _promotion(kind)],
        env={**os.environ, "FQ_CI_SOURCE_DIR": str(source)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert (source / "source.pack").read_bytes() == b"first"
    assert (retry / "source.pack").read_bytes() == b"retry"
    assert (abandoned / "source.pack").read_bytes() == b"retained"


def _coverage_script(job: str, name: str) -> str:
    document = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    script = next(
        step["run"]
        for step in document["jobs"][job]["steps"]
        if step.get("name") == name
    )
    assert isinstance(script, str)
    return script


@pytest.mark.parametrize(
    "fault", ["none", "stale-source", "missing-pack", "empty-pack"]
)
def test_plan_bundle_keeps_initial_source_before_full_fallback(
    tmp_path: Path, fault: str
) -> None:
    temporary = tmp_path / "temporary with spaces;$()"
    source = temporary / "ci-source"
    plan = temporary / "fresh collected plan"
    source.mkdir(parents=True)
    plan.mkdir()
    stale_bootstrap = temporary / "coverage-bootstrap"
    stale_plan = temporary / "coverage-plan"
    for directory in (stale_bootstrap, stale_plan):
        directory.mkdir()
        (directory / "retained").write_bytes(b"older task output")
    step_output = tmp_path / "bootstrap-output"

    identity = "a" * 40
    (source / "source.sha").write_text(
        ("b" * 40 if fault == "stale-source" else identity) + "\n"
    )
    initial = b"original verified incremental pack\0\xff"
    if fault != "missing-pack":
        (source / "source.pack").write_bytes(b"" if fault == "empty-pack" else initial)
    (plan / "plan.json").write_bytes(b"unchanged collected plan")
    env = {
        **os.environ,
        "RUNNER_TEMP": str(temporary),
        "FQ_CI_SOURCE_DIR": str(source),
        "GITHUB_SHA": identity,
        "GITHUB_OUTPUT": str(step_output),
    }
    result = subprocess.run(
        [
            "bash",
            "-e",
            "-c",
            _coverage_script(
                "coverage-plan", "Preserve the verified incremental coverage bootstrap"
            ),
        ],
        env=env,
        capture_output=True,
        timeout=10,
    )
    if fault != "none":
        assert result.returncode != 0
        assert not step_output.exists()
        assert not list(temporary.glob("fq-coverage-bootstrap.*"))
        assert not (plan / "source.pack").exists()
        assert (stale_bootstrap / "retained").read_bytes() == b"older task output"
        return
    assert result.returncode == 0, result.stderr
    bootstrap = Path(step_output.read_text().strip().removeprefix("path="))
    assert bootstrap.parent == temporary and bootstrap != stale_bootstrap
    assert (stale_bootstrap / "retained").read_bytes() == b"older task output"
    assert (stale_plan / "retained").read_bytes() == b"older task output"
    env.update(FQ_COVERAGE_BOOTSTRAP=str(bootstrap), FQ_COVERAGE_PLAN=str(plan))
    (source / "source.pack").write_bytes(b"large full-source fallback")
    result = subprocess.run(
        [
            "bash",
            "-e",
            "-c",
            _coverage_script(
                "coverage-plan",
                "Bundle the verified incremental source with the coverage plan",
            ),
        ],
        env=env,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert (plan / "source.pack").read_bytes() == initial
    assert (plan / "source.sha").read_text() == identity + "\n"
    assert (plan / "plan.json").read_bytes() == b"unchanged collected plan"


def test_bundled_plan_survives_full_source_retry_and_refuses_stale_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.ci.ci_coverage_plan import verify_plan, write_plan

    identity = "a" * 40
    monkeypatch.setenv("GITHUB_SHA", identity)
    temporary = tmp_path / "temporary with spaces;$()"
    source = temporary / "ci-source"
    stale_plan = temporary / "coverage-plan"
    stale_plan.mkdir(parents=True)
    (stale_plan / "retained").write_bytes(b"older task output")
    step_output = tmp_path / "plan-output"
    node = "tests/unit/test_original.py::test_original"
    write_plan((node,), source, 1)
    original = {p.name: p.read_bytes() for p in source.iterdir()}
    (source / "source.sha").write_text(identity + "\n")
    (source / "source.pack").write_bytes(b"incremental source")
    env = {
        **os.environ,
        "RUNNER_TEMP": str(temporary),
        "FQ_CI_SOURCE_DIR": str(source),
        "GITHUB_SHA": identity,
        "GITHUB_OUTPUT": str(step_output),
    }
    result = subprocess.run(
        [
            "bash",
            "-e",
            "-c",
            _coverage_script(
                "coverage-shard",
                "Preserve the verified coverage plan before source fallback",
            ),
        ],
        env=env,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    retry = source.with_name("ci-source-full-retry")
    retry.mkdir()
    (retry / "source.sha").write_text(identity + "\n")
    (retry / "source.pack").write_bytes(b"complete full source")
    result = subprocess.run(
        ["bash", "-e", "-c", _promotion("full")],
        env=env,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    plan = Path(step_output.read_text().strip().removeprefix("path="))
    assert plan.parent == temporary and plan != stale_plan
    assert (stale_plan / "retained").read_bytes() == b"older task output"
    assert {p.name: p.read_bytes() for p in plan.iterdir()} == original
    assert verify_plan(plan, 0).read_text().splitlines() == [node]
    assert set(p.name for p in source.iterdir()) == {"source.sha", "source.pack"}
    monkeypatch.setenv("GITHUB_SHA", "b" * 40)
    with pytest.raises(ValueError, match="source"):
        verify_plan(plan, 0)


@pytest.mark.parametrize("workflow", ["ci.yml", "local-gpu.yml"])
def test_fresh_job_stages_preserve_stale_shared_state_and_promote_only_their_retry(
    tmp_path: Path, workflow: str
) -> None:
    temporary = tmp_path / "runner temporary with spaces;$()"
    temporary.mkdir()
    retained = {}
    for name in [
        "ci-source",
        "ci-source-incremental-retry",
        "ci-source-incremental-abandoned",
    ]:
        directory = temporary / name
        directory.mkdir()
        content = ("earlier job " + name).encode()
        (directory / "source.pack").write_bytes(content)
        retained[name] = content
    steps = next(
        steps
        for steps in _steps(workflow)
        if any(step.get("id") == "source-stage" for step in steps)
    )
    allocator = next(step["run"] for step in steps if step.get("id") == "source-stage")
    promote = next(
        step["run"] for step in steps if step.get("id") == "source-incremental-promote"
    )
    roots = []
    for index in range(2):
        outputs, exports = tmp_path / f"outputs-{index}", tmp_path / f"exports-{index}"
        result = subprocess.run(
            ["bash", "-eo", "pipefail", "-c", allocator],
            env={
                **os.environ,
                "RUNNER_TEMP": str(temporary),
                "GITHUB_OUTPUT": str(outputs),
                "GITHUB_ENV": str(exports),
                "FQ_SOURCE_ARTIFACT_KEY": "123-1",
                "FQ_SOURCE_HEAD_SHA": "a" * 40,
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        source = Path(
            dict(line.split("=", 1) for line in outputs.read_text().splitlines())[
                "path"
            ]
        )
        environment = dict(
            line.split("=", 1) for line in exports.read_text().splitlines()
        )
        assert environment["FQ_CI_SOURCE_DIR"] == str(source)
        assert source.parent.parent == temporary and not source.exists()
        roots.append(source.parent)
        source.mkdir()
        (source / "source.pack").write_bytes(b"partial current job")
        retry = source.with_name(source.name + "-incremental-retry")
        retry.mkdir()
        (retry / "source.pack").write_bytes(b"verified current retry")
        (retry / "source.sha").write_bytes(b"current source identity")
        result = subprocess.run(
            ["bash", "-eo", "pipefail", "-c", promote],
            env={**os.environ, **environment},
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        assert (source / "source.pack").read_bytes() == b"verified current retry"
        assert (source / "source.sha").read_bytes() == b"current source identity"
        assert (
            source.with_name(source.name + "-incremental-abandoned") / "source.pack"
        ).read_bytes() == b"partial current job"
        assert not retry.exists()
    assert roots[0] != roots[1]
    for name, content in retained.items():
        assert (temporary / name / "source.pack").read_bytes() == content
