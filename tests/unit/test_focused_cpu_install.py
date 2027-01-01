"""Exercise the real focused job scripts with offline pip and timeout doubles."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
PYPI = "https://pypi.org/simple"
MIRROR = "https://mirror.invalid/simple"


def test_cold_python_bootstrap_is_scoped_to_setup() -> None:
    job = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"][
        "pr-focused-tests"
    ]
    assert "PIP_REQUIRE_VIRTUALENV" not in job["env"]
    steps = job["steps"]
    overrides = [
        step for step in steps if "PIP_REQUIRE_VIRTUALENV" in step.get("env", {})
    ]
    (bootstrap,) = overrides
    assert re.fullmatch(r"actions/setup-python@[0-9a-f]{40}", bootstrap["uses"])
    assert bootstrap["env"]["PIP_REQUIRE_VIRTUALENV"] == "false"
    isolation = steps[steps.index(bootstrap) + 1]
    assert isolation["uses"] == "./.github/actions/isolated-python"
    assert isolation["with"]["seed-wheel-responses"] == "true"


@pytest.mark.parametrize("torch", [False, True])
@pytest.mark.parametrize(
    ("index", "mirror_exit", "official_exit"),
    [(MIRROR, 0, 0), (MIRROR, 1, 0), (MIRROR, 124, 0), (MIRROR, 124, 1), (PYPI, 0, 1)],
)
def test_dependency_recovery(
    tmp_path: Path, torch: bool, index: str, mirror_exit: int, official_exit: int
) -> None:
    if torch:
        action = ROOT / ".github/actions/install-cpu-torch/action.yml"
        script = yaml.safe_load(action.read_text())["runs"]["steps"][0]["run"]
        requirement = "torch>=2.13,<2.14"
    else:
        workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
        script = next(
            step["run"]
            for step in workflow["jobs"]["pr-focused-tests"]["steps"]
            if step.get("name") == "Install focused CPU test dependencies"
        )
        requirement = "--no-build-isolation -e .[dev,viz,examples,openfermion,chemistry-hdf5,chemistry-pyscf]"
    for name, body in {
        "timeout": """
test "$1" = --kill-after=10s
echo "$2" >> deadlines
shift 2
exec "$@"
""",
        "python": """
if [ "$1" = -c ]; then exit 0; fi
if [ "$3" = check ]; then echo check >> calls; exit 0; fi
echo "$PIP_INDEX_URL $*" >> calls
if [ "$PIP_INDEX_URL" = "$MIRROR" ]; then exit "$MIRROR_EXIT"; fi
exit "$OFFICIAL_EXIT"
""",
    }.items():
        executable = tmp_path / name
        executable.write_text("#!/bin/bash -e\n" + body)
        executable.chmod(0o755)
    result = subprocess.run(
        ["bash", "-eu", "-c", script],
        cwd=tmp_path,
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.defpath}",
            "PIP_INDEX_URL": index,
            "MIRROR": MIRROR,
            "MIRROR_EXIT": str(mirror_exit),
            "OFFICIAL_EXIT": str(official_exit),
            "RUNNER_ENVIRONMENT": "self-hosted",
            "FQ_CPU_WHEEL_CACHE": str(tmp_path / "absent"),
            "FQ_TEST_FILES": "tests/test_algorithm_examples.py",
            "OPENFERMION_SELECTED": "true",
            "JAX_SELECTED": "false",
            "QEC_SELECTED": "false",
        },
        timeout=10,
        check=False,
    )
    sources = [index]
    if index == MIRROR and mirror_exit:
        sources.append(PYPI)
    expected = [f"{source} -m pip install {requirement}" for source in sources]
    failed = sources[-1] == PYPI and official_exit != 0
    assert (result.returncode != 0) == failed
    if not failed and not torch:
        expected.append("check")
    assert (tmp_path / "calls").read_text().splitlines() == expected
    if index == MIRROR:
        limits = ["120s", "120s"] if torch else ["300s", "480s"]
        assert (tmp_path / "deadlines").read_text().splitlines() == limits[
            : len(sources)
        ]
