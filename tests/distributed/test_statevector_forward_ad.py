"""Two-rank forward-AD differential execution through Gloo."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.distributed, pytest.mark.distributed_cpu]
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("owners", (False, True))
def test_two_rank_gloo_forward_ad_matches_dense(owners: bool, tmp_path: Path) -> None:
    store = tmp_path / "rendezvous"
    command = [
        sys.executable,
        str(ROOT / "tests/distributed/statevector_forward_ad.py"),
        "--backend",
        "gloo",
        "--store-file",
        str(store),
    ]
    if owners:
        command.append("--owners")
    processes = []
    for rank in range(2):
        environment = dict(os.environ)
        python_path = environment.get("PYTHONPATH")
        environment.update(
            {
                "RANK": str(rank),
                "WORLD_SIZE": "2",
                "LOCAL_RANK": str(rank),
                "LOCAL_WORLD_SIZE": "2",
                "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo",
                "FQ_STATEVECTOR_FORWARD_TANGENT_ENGINE": "native",
                "PYTHONPATH": (
                    str(ROOT)
                    if python_path is None
                    else f"{ROOT}{os.pathsep}{python_path}"
                ),
            }
        )
        processes.append(
            subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=environment,
            )
        )
    outputs = []
    for process in processes:
        stdout, stderr = process.communicate(timeout=120)
        if process.returncode != 0:
            raise AssertionError(
                f"rank exited with {process.returncode}\nstdout:\n{stdout}\n"
                f"stderr:\n{stderr}"
            )
        outputs.append(stdout)
    joined = "".join(outputs)
    assert joined.count('"tangent_matches_dense": true') == 2
    if owners:
        assert joined.count('"owners": [0, 1]') == 2
