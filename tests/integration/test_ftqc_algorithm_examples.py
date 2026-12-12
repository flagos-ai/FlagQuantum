"""Execute FTQC examples lacking an existing domain-test caller."""

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OWNERS = json.loads((ROOT / "tests/fixtures/ftqc_algorithm_examples.json").read_text())
SELF = Path(__file__).relative_to(ROOT).as_posix()
EXAMPLES = sorted(name for name, owners in OWNERS.items() if owners == [SELF])
pytestmark = [pytest.mark.integration, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("name", EXAMPLES)
def test_ftqc_example_executes(name: str, tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("sympy")
    pytest.importorskip("cirq")
    module = f"examples.algorithms.{name}"
    example = importlib.import_module(module)
    if hasattr(example, "main"):
        arguments = (
            [str(tmp_path / "resources.svg")] if name == "resource_flame_graph" else []
        )
        result = subprocess.run(
            [sys.executable, "-m", module, *arguments],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.strip(), name
    else:
        assert any(not key.startswith("_") for key in vars(example)), name
