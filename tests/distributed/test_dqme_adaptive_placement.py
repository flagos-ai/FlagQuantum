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


@pytest.mark.distributed
@pytest.mark.distributed_cpu
def test_prefix_workers_replay_and_return_gradients_on_all_ranks() -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--rdzv-backend=c10d",
            "--rdzv-endpoint=127.0.0.1:0",
            "--local-addr=127.0.0.1",
            "--nproc-per-node=4",
            "-m",
            "tests.distributed.test_dqme_adaptive_placement",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=120,
    )


if __name__ == "__main__":
    from unittest.mock import patch

    import torch

    import flagquantum as fq
    from flagquantum.runtime.evolution import sharded

    torch.set_num_threads(1)
    d = fq.dynamics
    # Exercise the NCCL placement decision with a real Gloo transport.
    with (
        fq.distributed(device="cpu", backend="gloo") as ctx,
        patch.object(sharded, "_can_narrow", return_value=True),
    ):

        def run(auto):
            strength = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
            model = d.OpenQuantumSystem(
                hamiltonian=fq.X(0) + 0.3 * fq.Z(0),
                coupling=fq.Z(0),
                bath=d.BosonicBath(
                    eta=strength * torch.ones(7, dtype=torch.float64) / 7,
                    gamma=torch.linspace(0.5, 2.0, 7, dtype=torch.float64),
                ),
            )
            result = fq.run(
                model,
                solver=(
                    d.DQME(max_tier="auto", tier_limit=8, tolerance=1e-12)
                    if auto
                    else d.DQME(max_tier=6, shard_hierarchy=True)
                ),
                initial_state="0",
                times=[0.0, 0.05, 0.1, 0.15, 0.2],
                outputs=fq.expectation(fq.Z(0)),
                options=fq.ExecutionOptions(
                    device="cpu", method="auto", require_gradients=True
                ),
            )
            return result, torch.autograd.grad(result.expectation()[-1], strength)[0]

        reference, expected = run(False)
        assert reference.plan.to_dict()["active_ranks"] == 4
        with patch.object(
            torch.distributed, "new_group", wraps=torch.distributed.new_group
        ) as create:
            for _ in range(2):
                result, grad = run(True)
                info = result.plan.to_dict()
                assert info["active_ranks"] == 2 and info["world_size"] == 4
                assert info["owns_hierarchy"] == (ctx.rank < 2)
                shard = result.plan.shard
                part = shard.part
                peaks = torch.tensor(
                    [
                        sum(part.outgoing) * shard.block_bytes,
                        sum(part.incoming) * shard.block_bytes,
                        part.domain.total,
                        sum(map(len, part.domain.edges)),
                    ]
                )
                torch.distributed.all_reduce(peaks, op=torch.distributed.ReduceOp.MAX)
                estimate = info["distribution_estimate"]
                assert peaks.tolist() == [
                    estimate["peak_send_bytes_per_stage"],
                    estimate["peak_receive_bytes_per_stage"],
                    estimate["peak_rows_with_halo"],
                    estimate["peak_local_links"],
                ]
                assert [trial.active_ranks for trial in result.convergence.history] == [
                    1,
                    1,
                    2,
                ]
                assert result.convergence.replay_seconds is not None
                if ctx.rank >= 2:
                    assert info["local_state_bytes"] == 0
                    assert info["communication"]["exchanges"] == 0
                torch.testing.assert_close(
                    result.density_matrices,
                    reference.density_matrices,
                    rtol=0,
                    atol=1e-11,
                )
                torch.testing.assert_close(grad, expected, rtol=0, atol=1e-11)
            assert create.call_count == 1
