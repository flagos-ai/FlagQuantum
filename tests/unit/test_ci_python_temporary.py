"""Build scratch files belong to the isolated Python job volume."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("creation_fails", [False, True])
def test_python_build_temporary_directory_is_private_and_persisted(
    tmp_path: Path, creation_fails: bool
) -> None:
    action = yaml.safe_load(
        (ROOT / ".github/actions/isolated-python/action.yml").read_text()
    )
    command = action["runs"]["steps"][0]["run"]
    executable = tmp_path / "bin"
    executable.mkdir()
    python = executable / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, tempfile\n"
        "with tempfile.NamedTemporaryFile() as scratch:\n"
        "    with open(os.environ['CALL_LOG'], 'a') as stream:\n"
        "        stream.write(json.dumps({'scratch': scratch.name, "
        "'tmpdir': os.environ.get('TMPDIR')}) + '\\n')\n"
    )
    python.chmod(0o755)
    if creation_fails:
        mktemp = executable / "mktemp"
        mktemp.write_text("#!/bin/sh\nexit 1\n")
        mktemp.chmod(0o755)
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    shared = tmp_path / "shared-temp"
    shared.mkdir()
    sentinel = shared / "other-job"
    sentinel.write_text("keep")
    call_log = tmp_path / "calls.jsonl"
    job_directories: list[Path] = []
    for index in range(2):
        environment_file = tmp_path / f"environment-{index}"
        environment = {
            **os.environ,
            "PATH": f"{executable}{os.pathsep}{os.environ['PATH']}",
            "TMPDIR": str(shared),
            "RUNNER_TEMP": str(runner_temp),
            "GITHUB_ENV": str(environment_file),
            "GITHUB_PATH": str(tmp_path / f"path-{index}"),
            "CALL_LOG": str(call_log),
            "RUNNER_ENVIRONMENT": "github-hosted",
            "FQ_RUNNER_KIND": "",
        }
        result = subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c", command],
            env=environment,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if creation_fails:
            assert result.returncode != 0
            assert not call_log.exists()
            assert not environment_file.exists()
            continue
        assert result.returncode == 0, result.stderr
        recorded = json.loads(call_log.read_text().splitlines()[-1])
        job_directory = Path(recorded["tmpdir"])
        assert job_directory.parent == runner_temp
        assert Path(recorded["scratch"]).parent == job_directory
        assert f"TMPDIR={job_directory}" in environment_file.read_text().splitlines()
        job_directories.append(job_directory)
    assert sentinel.read_text() == "keep"
    if not creation_fails:
        assert len(set(job_directories)) == 2


@pytest.mark.parametrize("case", ["enabled", "disabled", "absent", "corrupt"])
def test_isolated_python_seeds_only_valid_wheel_responses_when_requested(
    tmp_path: Path, case: str
) -> None:
    import zipfile

    action = yaml.safe_load(
        (ROOT / ".github/actions/isolated-python/action.yml").read_text()
    )
    assert action["inputs"]["seed-wheel-responses"]["default"] == "false"
    commands = tmp_path / "commands"
    commands.mkdir()
    calls = tmp_path / "calls.jsonl"
    python = commands / "python"
    helper = ROOT / "tools/ci/ci_pip_wheel_cache.py"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['CALL_LOG'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1:3] == ['-m', 'venv']:\n"
        "    sys.exit(0)\n"
        "if sys.argv[1] == 'tools/ci/ci_pip_wheel_cache.py':\n"
        f"    os.execv(sys.executable, [sys.executable, {str(helper)!r}, *sys.argv[2:]])\n"
        "raise AssertionError('unexpected Python command')\n"
    )
    python.chmod(0o755)
    public = tmp_path / "public wheels"
    public.mkdir()
    private = tmp_path / "private pip cache"
    relative = Path("http-v2/a/b/wheel.body")
    source = public / "pip-http" / relative
    if case != "absent":
        source.parent.mkdir(parents=True)
        with zipfile.ZipFile(source, "w") as wheel:
            wheel.writestr("example-1.dist-info/WHEEL", "Wheel-Version: 1.0\n")
            wheel.writestr("example.py", "retained wheel bytes\n")
        if case == "corrupt":
            source.write_bytes(b"PK\x03\x04truncated archive")
        source.with_suffix("").write_bytes(b"opaque original HTTP response metadata")
        index = source.with_name("index.body")
        index.write_text('{"versions":["stale"]}')
        index.with_suffix("").write_bytes(b"old index response metadata")
    live_index = private / "http-v2/a/b/index.body"
    live_index.parent.mkdir(parents=True)
    live_index.write_bytes(b"current live version-discovery response")
    runner_temp = tmp_path / "runner temporary"
    runner_temp.mkdir()
    environment_file = tmp_path / "environment"
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", action["runs"]["steps"][0]["run"]],
        cwd=ROOT,
        env={
            **os.environ,
            "PATH": f"{commands}{os.pathsep}{os.environ['PATH']}",
            "CALL_LOG": str(calls),
            "RUNNER_TEMP": str(runner_temp),
            "RUNNER_ENVIRONMENT": "self-hosted",
            "RUNNER_OS": "Linux",
            "GITHUB_ENV": str(environment_file),
            "GITHUB_PATH": str(tmp_path / "path"),
            "FQ_INHERIT_INSTALLED_DEPENDENCIES": "false",
            "FQ_RUNNER_KIND": "",
            "FQ_SELF_HOSTED_PYPI_INDEX": "https://pypi.org/simple",
            "FQ_CPU_WHEEL_CACHE": str(public),
            "PIP_CACHE_DIR": str(private),
            "FQ_SEED_WHEEL_RESPONSES": str(case != "disabled").lower(),
        },
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert (result.returncode != 0) == (case == "corrupt"), result.stderr
    recorded = [json.loads(line) for line in calls.read_text().splitlines()]
    seeded = [row for row in recorded if row[0] == "tools/ci/ci_pip_wheel_cache.py"]
    assert bool(seeded) == (case in {"enabled", "corrupt"})
    assert live_index.read_bytes() == b"current live version-discovery response"
    target = private / relative
    if case == "enabled":
        assert target.read_bytes() == source.read_bytes()
        assert (
            target.with_suffix("").read_bytes() == source.with_suffix("").read_bytes()
        )
        assert seeded == [
            ["tools/ci/ci_pip_wheel_cache.py", str(public / "pip-http"), str(private)]
        ]
    else:
        assert not target.exists()
    assert not list(private.rglob(".fq-wheel-*"))
    assert "PYTHONPATH=\n" in environment_file.read_text()
    assert f"PIP_CACHE_DIR={private}\n" in environment_file.read_text()
