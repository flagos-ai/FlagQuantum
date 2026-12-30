from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.distributed, pytest.mark.distributed_cpu]
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("world_size", (2, 3, 4))
def test_heisenberg_mpo_matches_termwise_value_and_gradient(world_size: int) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world_size}",
            str(ROOT / "tests/distributed/mps_heisenberg_mpo_runtime.py"),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
        env=dict(os.environ),
    )
    assert completed.stdout.count('"heisenberg_mpo_value_passed": true') == world_size
    assert (
        completed.stdout.count('"heisenberg_mpo_gradient_passed": true') == world_size
    )
    assert (
        completed.stdout.count('"statevector_gradient_parity_passed": true')
        == world_size
    )
    assert completed.stdout.count('"objective_scan_pairs": 1') == world_size
