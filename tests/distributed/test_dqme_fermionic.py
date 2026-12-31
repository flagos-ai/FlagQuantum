"""Exercise gradients and automatic placement on real CPU collectives."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.distributed
@pytest.mark.distributed_cpu
def test_mixed_fermionic_shards():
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
            "examples.simulation.dqme_fermionic_parallel",
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        stdout=subprocess.PIPE,
        timeout=150,
    )
    reports = [
        json.loads(line)
        for line in run.stdout.splitlines()
        if line.startswith('{"placement"')
    ]
    assert [r["placement"] for r in reports] == ["sharded", "auto"]
    assert all(r["distributed"] and r["gradient_error"] < 1e-10 for r in reports)
