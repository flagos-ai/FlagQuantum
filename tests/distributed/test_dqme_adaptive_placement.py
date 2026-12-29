"""Exercise both placement transitions in a real collective search."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.distributed
@pytest.mark.distributed_cpu
def test_thermal_order_can_restart_locally_after_a_sharded_tier() -> None:
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--rdzv-backend=c10d",
            "--rdzv-endpoint=127.0.0.1:0",
            "--local-addr=127.0.0.1",
            "--nproc-per-node=4",
            "-m",
            "examples.simulation.dqme_accuracy_parallel",
            "--budget",
            "80000",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=240,
        text=True,
        stdout=subprocess.PIPE,
    )
    report = json.loads(run.stdout.strip().splitlines()[-1])
    assert report["trials"][-3:] == [
        [6, 4, 330, True, "local_storage_exceeds_budget"],
        [7, 2, 45, False, "small_hierarchy"],
        [7, 4, 495, True, "local_storage_exceeds_budget"],
    ]
    assert report["density_error"] < 1e-10
    assert report["gradient_error"] < 1e-9
