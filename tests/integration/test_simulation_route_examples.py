"""Execute the copyable CPU workflows in isolated interpreter processes."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_cpu_route_example(backend: str) -> None:
    if backend == "jax":
        pytest.importorskip("jax")
    completed = subprocess.run(
        [sys.executable, "-m", f"examples.simulation.routes.{backend}_cpu_statevector"],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    report = json.loads(completed.stdout)
    assert report["backend"] == backend
    assert report["actual_device"] == "cpu"
    assert report["replay_verified"] is True
    assert report["initial_loss"] == pytest.approx(0.1175789)
    assert report["updated_loss"] == pytest.approx(0.0976357)
    assert report["gradient"] == pytest.approx(0.2968214)
