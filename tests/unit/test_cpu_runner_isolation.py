"""Exercise private CPU environments, package mirrors and launcher isolation."""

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
WORKFLOWS = ROOT / ".github/workflows"


def test_isolation_rejects_host_packages_and_reuses_no_previous_environment(
    tmp_path: Path,
) -> None:
    action = yaml.safe_load(
        (ROOT / ".github/actions/isolated-python/action.yml").read_text()
    )
    script = action["runs"]["steps"][0]["run"]
    host_packages = tmp_path / "host-packages"
    host_packages.mkdir()
    (host_packages / "fq_host_only.py").write_text("HOST_PACKAGE = True\n")
    base_env = os.environ.copy()
    runtime_library_path = os.pathsep.join(
        [
            entry
            for entry in base_env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
            if entry
            and "/site-packages/" not in entry
            and "/dist-packages/" not in entry
        ]
        + ["/opt/selected-python/lib", "/usr/local/cuda/compat/lib"]
    )
    base_env.update(
        RUNNER_TEMP=str(tmp_path),
        PYTHONPATH=str(host_packages),
        PYTHONHOME="/unavailable-host-python",
        PIP_INDEX_URL="https://incomplete.example/simple",
        LD_LIBRARY_PATH=(
            "/usr/local/lib/python3.12/dist-packages/torch/lib:"
            "/opt/venv/lib/python3.12/site-packages/torch_tensorrt/lib:"
            + runtime_library_path
            + ":"
        ),
        FQ_BASE_ENV="/unverified-preinstalled-stack",
        ACTIONS_RUNNER_HOOK_JOB_STARTED="/unavailable-hook",
        PATH=str(Path(sys.executable).parent) + os.pathsep + base_env["PATH"],
    )
    curl = tmp_path / "curl"
    curl.write_text(
        "#!/bin/bash\n"
        'test "$MIRROR_STATE" != unavailable || exit 22\n'
        'printf "%s\\n" "filelock-1.0.whl setuptools-77.0.3.whl"\n'
        'test "$MIRROR_STATE" != partial || exit 28\n'
    )
    curl.chmod(0o755)
    wheel_cache = tmp_path / "public-wheels"
    wheel_cache.mkdir()
    environments = []
    for attempt, (runner_environment, mirror_state) in enumerate(
        [
            ("self-hosted", "healthy"),
            ("self-hosted", "partial"),
            ("self-hosted", "unavailable"),
            ("github-hosted", "unavailable"),
        ]
    ):
        path_file = tmp_path / f"path-{attempt}"
        env_file = tmp_path / f"env-{attempt}"
        env = {
            **base_env,
            "GITHUB_PATH": str(path_file),
            "GITHUB_ENV": str(env_file),
            "RUNNER_ENVIRONMENT": runner_environment,
            "RUNNER_OS": "Linux",
            "PATH": str(tmp_path) + os.pathsep + base_env["PATH"],
            "MIRROR_STATE": mirror_state,
            "FQ_SELF_HOSTED_PYPI_INDEX": "https://mirror.example/simple",
            "PIP_CACHE_DIR": str(tmp_path / "pip-cache"),
            "PIP_NO_CACHE_DIR": "1",
            "PIP_FIND_LINKS": "",
            "FQ_CPU_WHEEL_CACHE": str(wheel_cache),
        }
        subprocess.run(["bash", "-eu", "-c", script], env=env, check=True, timeout=45)
        exported = dict(
            line.split("=", 1) for line in env_file.read_text().splitlines()
        )
        assert exported["PIP_INDEX_URL"] == (
            "https://mirror.example/simple"
            if mirror_state in {"healthy", "partial"}
            else "https://pypi.org/simple"
        )
        if runner_environment == "self-hosted":
            assert exported["PIP_CACHE_DIR"] == env["PIP_CACHE_DIR"]
            assert exported["PIP_NO_CACHE_DIR"] == ""
            assert exported["PIP_FIND_LINKS"] == str(wheel_cache)
            assert exported["PIP_DEFAULT_TIMEOUT"] == "60"
            assert exported["PIP_RETRIES"] == "2"
        else:
            assert "PIP_CACHE_DIR" not in exported
        assert exported["LD_LIBRARY_PATH"] == runtime_library_path
        venv = Path(exported["VIRTUAL_ENV"])
        environments.append(venv)
        assert path_file.read_text().strip() == str(venv / "bin")
        assert (
            "include-system-site-packages = false" in (venv / "pyvenv.cfg").read_text()
        )
        subprocess.run(
            [
                str(venv / "bin/python"),
                "-c",
                "import importlib.util, sys; "
                "assert sys.prefix != sys.base_prefix; "
                "assert importlib.util.find_spec('fq_host_only') is None",
            ],
            env={**env, **exported},
            check=True,
            timeout=10,
        )
    assert len(set(environments)) == len(environments)


def test_source_hygiene_checkout_does_not_require_unneeded_git_lfs() -> None:
    document = yaml.safe_load((WORKFLOWS / "pre-commit.yaml").read_text())
    checkouts = [
        step
        for step in document["jobs"]["pre-commit"]["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    assert checkouts
    assert "filter=lfs" not in (ROOT / ".gitattributes").read_text()
    assert all(not step.get("with", {}).get("lfs", False) for step in checkouts)


def test_cpu_wheel_cache_defaults_to_the_shared_readable_runner_directory() -> None:
    action = yaml.safe_load(
        (ROOT / ".github/actions/install-cpu-torch/action.yml").read_text()
    )
    script = action["runs"]["steps"][0]["run"]
    assert (
        "${FQ_CPU_WHEEL_CACHE:-/opt/flagquantum-runners/tools/public-wheels}" in script
    )
    assert "/root/" not in script


@pytest.mark.parametrize("cache_location", ["configured", "provisioned"])
@pytest.mark.parametrize("dependency_cache_state", ["hit", "miss"])
@pytest.mark.parametrize("cache_state", ["absent", "hit", "miss"])
@pytest.mark.parametrize("torch_spec", ["torch>=2.13,<2.14", "torch>=2.10,<2.11"])
@pytest.mark.parametrize(
    ("runner_environment", "mirror_failure"),
    [
        ("self-hosted", "none"),
        ("self-hosted", "error"),
        ("self-hosted", "timeout"),
        ("github-hosted", "none"),
    ],
)
def test_cpu_wheel_mirror_fallback_preserves_the_official_hosted_route(
    tmp_path: Path,
    runner_environment: str,
    mirror_failure: str,
    torch_spec: str,
    cache_state: str,
    cache_location: str,
    dependency_cache_state: str,
) -> None:
    action = yaml.safe_load(
        (ROOT / ".github/actions/install-cpu-torch/action.yml").read_text()
    )
    cache = tmp_path / "cpu-wheels"
    script = action["runs"]["steps"][0]["run"]
    if cache_location == "provisioned":
        script = script.replace(
            "/opt/flagquantum-runners/tools/public-wheels", str(cache)
        )
    if cache_state != "absent":
        cache.mkdir()
    log = tmp_path / "pip-calls.jsonl"
    fake_python = tmp_path / "python"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "with open(os.environ['PIP_CALL_LOG'], 'a') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1] == '-c' and 'Requirement' in sys.argv[2]:\n"
        "    raise SystemExit(1)\n"
        "if '--find-links' in sys.argv and os.environ['EXPECTED_WHEEL_CACHE'] in sys.argv:\n"
        "    if '--no-deps' not in sys.argv:\n"
        "        raise SystemExit(0 if os.environ['DEPENDENCY_CACHE_STATE'] == 'hit' else 1)\n"
        "    raise SystemExit(0 if os.environ['CACHE_STATE'] == 'hit' else 1)\n"
        "if 'download' in sys.argv:\n"
        "    if os.environ['MIRROR_FAILURE'] == 'error':\n"
        "        raise SystemExit(1)\n"
        "    destination = pathlib.Path(sys.argv[sys.argv.index('--dest') + 1])\n"
        "    (destination / 'torch-2.13.0+cpu.whl').touch()\n"
    )
    fake_python.chmod(0o755)
    fake_timeout = tmp_path / "timeout"
    fake_timeout.write_text(
        "#!/bin/bash\n"
        'test "$1" = --kill-after=10s || exit 2\n'
        'case "$2" in\n'
        '180s) if [ "$MIRROR_FAILURE" = timeout ]; then exit 124; fi ;;\n'
        "300s) ;;\n"
        "*) exit 2 ;;\n"
        "esac\n"
        "shift 2\n"
        'exec "$@"\n'
    )
    fake_timeout.chmod(0o755)
    subprocess.run(
        ["bash", "-eu", "-c", script],
        env={
            **os.environ,
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "PIP_INDEX_URL": "https://pypi.org/simple",
            "PIP_CALL_LOG": str(log),
            "MIRROR_FAILURE": mirror_failure,
            "CACHE_STATE": cache_state,
            "DEPENDENCY_CACHE_STATE": dependency_cache_state,
            "FQ_CPU_WHEEL_CACHE": str(cache) if cache_location == "configured" else "",
            "EXPECTED_WHEEL_CACHE": str(cache),
            "FQ_TORCH_SPEC": torch_spec,
            "RUNNER_ENVIRONMENT": runner_environment,
            "RUNNER_TEMP": str(tmp_path),
        },
        check=True,
        timeout=15,
    )
    commands = [json.loads(line) for line in log.read_text().splitlines()]
    pip_calls = [command for command in commands if command[:2] == ["-m", "pip"]]
    dependency_cache_calls = [
        call for call in pip_calls if str(cache) in call and "--no-deps" not in call
    ]
    if runner_environment == "self-hosted" and cache_state != "absent":
        assert dependency_cache_calls == [
            [
                "-m",
                "pip",
                "install",
                "--no-index",
                "--find-links",
                str(cache),
                torch_spec,
            ]
        ]
        dependency_index = pip_calls.index(dependency_cache_calls[0])
        if dependency_cache_state == "hit":
            assert dependency_index == len(pip_calls) - 1
        else:
            assert pip_calls[dependency_index + 1] == [
                "-m",
                "pip",
                "install",
                torch_spec,
            ]
        # Normalize only the dependency-resolution phase for the existing
        # independent Torch wheel route assertions below.
        pip_calls = pip_calls[:dependency_index] + [
            ["-m", "pip", "install", torch_spec]
        ]
    else:
        assert not dependency_cache_calls
    cached = [call for call in pip_calls if str(cache) in call]
    if runner_environment == "self-hosted" and cache_state != "absent":
        assert cached == [
            [
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--find-links",
                str(cache),
                torch_spec,
            ]
        ]
        if cache_state == "hit":
            assert len(pip_calls) == 2
            assert pip_calls[-1] == ["-m", "pip", "install", torch_spec]
            assert not list(tmp_path.glob("fq-cpu-wheel.*"))
            return
        pip_calls = [call for call in pip_calls if str(cache) not in call]
    else:
        assert not cached
    official = "https://download.pytorch.org/whl/cpu"
    mirror = "https://mirrors.aliyun.com/pytorch-wheels/cpu/"
    if runner_environment == "self-hosted" and mirror_failure != "timeout":
        assert mirror in pip_calls[0]
        assert "--no-index" in pip_calls[0] and "--no-deps" in pip_calls[0]
        assert pip_calls[0][2] == "download"
    if runner_environment == "self-hosted" and mirror_failure == "none":
        assert len(pip_calls) == 3
        assert official not in str(pip_calls)
        assert "--no-deps" in pip_calls[1]
        assert pip_calls[2] == ["-m", "pip", "install", torch_spec]
    else:
        assert official in pip_calls[-2]
        assert "--no-deps" in pip_calls[-2]
        assert torch_spec in pip_calls[-2]
    if runner_environment == "github-hosted":
        assert len(pip_calls) == 2
        assert mirror not in str(pip_calls)
    assert pip_calls[-1] == ["-m", "pip", "install", torch_spec]
    assert "--index-url" not in pip_calls[-1]
    assert commands[-1][0] == "-c"
    assert "torch.version.cuda is None" in commands[-1][1]
    assert not list(tmp_path.glob("fq-cpu-wheel.*"))


def test_shared_tier_clears_platform_ranks_without_changing_test_selection(
    tmp_path: Path,
) -> None:
    workflow = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())
    command = next(
        step["run"]
        for step in workflow["jobs"]["distributed-cpu-shard"]["steps"]
        if "python tools/ci/ci_tier.py pr-distributed" in str(step.get("run", ""))
    )
    for field, value in {"command": 0, "shards": 4, "shard": 0}.items():
        command = command.replace("${{ matrix." + field + " }}", str(value))
    bindir = tmp_path / "bin"
    bindir.mkdir()
    output = tmp_path / "result.json"
    interpreter = bindir / "python"
    interpreter.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['FQ_RANK_TEST_RESULT'], 'w') as stream:\n"
        "    json.dump({'args': sys.argv[1:], 'env': dict(os.environ)}, stream)\n"
    )
    interpreter.chmod(0o755)
    inherited = {
        "RANK": "0",
        "WORLD_SIZE": "1",
        "LOCAL_RANK": "0",
        "LOCAL_WORLD_SIZE": "1",
        "GROUP_RANK": "0",
        "NODE_RANK": "0",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29500",
    }
    environment = {
        **os.environ,
        **inherited,
        "PATH": str(bindir) + os.pathsep + os.environ["PATH"],
        "FQ_RANK_TEST_RESULT": str(output),
    }
    subprocess.run(["bash", "-ec", command], env=environment, check=True, timeout=20)
    result = json.loads(output.read_text())
    assert result["args"] == [
        "tools/ci/ci_tier.py",
        "pr-distributed",
        "--command-index",
        "0",
        "--shard-count",
        "4",
        "--shard-index",
        "0",
    ]
    assert not (set(inherited) & set(result["env"]))
    assert environment["RANK"] == "0"
    # Launched coverage still runs under two real ranks on the A800 runtime job.
    runtime = workflow["jobs"]["cpu-runtime"]["steps"]
    assert any(
        step.get("run")
        == "torchrun --standalone --nproc-per-node=2 -m pytest -m distributed_launch -q"
        for step in runtime
    )


def test_jax_launcher_coverage_uses_actual_two_rank_topology() -> None:
    document = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())
    steps = document["jobs"]["distributed-cpu-shard"]["steps"]
    launched = next(
        step
        for step in steps
        if "test_hybrid_jax_runtime.py" in str(step.get("run", ""))
    )
    assert launched["run"] == (
        "torchrun --standalone --nproc-per-node=2 -m pytest "
        "tests/distributed/test_hybrid_jax_runtime.py -q"
    )
    assert launched["timeout-minutes"] == 10
    assert "PYTEST_ADDOPTS" not in launched.get("env", {})


@pytest.mark.parametrize(
    ("version", "cuda", "ready"),
    [
        ("2.13.0+cpu", None, True),
        ("2.14.0+cpu", None, False),
        ("2.13.0+cu130", "13.0", False),
        ("2.13.0", None, False),
    ],
)
def test_cached_torch_probe_rejects_wrong_version_or_accelerator_build(
    tmp_path: Path, version: str, cuda: str | None, ready: bool
) -> None:
    import shlex

    action = yaml.safe_load(
        (ROOT / ".github/actions/install-cpu-torch/action.yml").read_text()
    )
    command = next(
        line.strip()
        for line in action["runs"]["steps"][0]["run"].splitlines()
        if line.strip().startswith("if python -c")
    )
    probe = shlex.split(command)[3]
    (tmp_path / "torch.py").write_text(
        f"__version__ = {version!r}\n" f"class version:\n    cuda = {cuda!r}\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        env={
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "FQ_TORCH_SPEC": "torch>=2.13,<2.14",
        },
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert (result.returncode == 0) == ready, result.stderr.decode()


@pytest.mark.parametrize("inherit_cache", [False, True])
def test_minimal_dependency_environment_can_exclude_installed_cache(
    tmp_path: Path, inherit_cache: bool
) -> None:
    action = yaml.safe_load(
        (ROOT / ".github/actions/isolated-python/action.yml").read_text()
    )
    cached = tmp_path / "dependency-cache"
    cached.mkdir()
    (cached / "fq_cached_optional_probe.py").write_text("CACHED_PACKAGE = True\n")
    marker = tmp_path / "cache-hook-used"
    hook = tmp_path / "cached-environment.sh"
    hook_script = r"""#!/bin/bash
set -eu
"$FQ_JOB_PYTHON" -m venv --without-pip "$FQ_JOB_VENV"
site_directory="$("$FQ_JOB_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' "$FQ_BASE_ENV" > "$site_directory/dependency-cache.pth"
: > "$FQ_CACHE_TEST_MARKER"
printf '%s\n' "$FQ_JOB_VENV/bin" >> "$GITHUB_PATH"
printf 'VIRTUAL_ENV=%s\n' "$FQ_JOB_VENV" >> "$GITHUB_ENV"
"""
    hook.write_text(hook_script)
    hook.chmod(0o755)
    path_file = tmp_path / "github-path"
    env_file = tmp_path / "github-environment"
    environment = {
        **os.environ,
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        "RUNNER_TEMP": str(tmp_path),
        "RUNNER_ENVIRONMENT": "github-hosted",
        "RUNNER_OS": "Linux",
        "FQ_RUNNER_KIND": "cpu",
        "FQ_BASE_ENV": str(cached),
        "ACTIONS_RUNNER_HOOK_JOB_STARTED": str(hook),
        "FQ_CACHE_TEST_MARKER": str(marker),
        "FQ_INHERIT_INSTALLED_DEPENDENCIES": str(inherit_cache).lower(),
        "FQ_SELF_HOSTED_PYPI_INDEX": "",
        "LD_LIBRARY_PATH": str(tmp_path),
        "FQ_TORCH_SPEC": "fq-absent-isolation-test-wheel==0",
        "GITHUB_PATH": str(path_file),
        "GITHUB_ENV": str(env_file),
        "PYTHONPATH": str(cached),
    }
    subprocess.run(
        ["bash", "-eu", "-c", action["runs"]["steps"][0]["run"]],
        env=environment,
        check=True,
        timeout=60,
    )
    assert marker.exists() == inherit_cache
    exported = dict(line.split("=", 1) for line in env_file.read_text().splitlines())
    executable = Path(path_file.read_text().splitlines()[-1]) / "python"
    result = subprocess.run(
        [
            str(executable),
            "-I",
            "-c",
            "import importlib.util, json; "
            "print(json.dumps(importlib.util.find_spec('fq_cached_optional_probe') is not None))",
        ],
        env={**environment, **exported},
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert json.loads(result.stdout) == inherit_cache


def test_native_fermion_requires_a_fresh_dependency_environment() -> None:
    action = yaml.safe_load(
        (ROOT / ".github/actions/isolated-python/action.yml").read_text()
    )
    assert action["inputs"]["inherit-installed-dependencies"]["default"] == "true"
    job = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]["native-fermion"]
    isolation = [
        step
        for step in job["steps"]
        if step.get("uses") == "./.github/actions/isolated-python"
    ]
    assert len(isolation) == 1
    assert isolation[0]["with"]["inherit-installed-dependencies"] == "false"
