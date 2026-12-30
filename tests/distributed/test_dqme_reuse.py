"""Verify cache ownership and collective replay decisions with a real Gloo group."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.distributed
@pytest.mark.distributed_cpu
def test_shard_reuse():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--rdzv-backend=c10d",
            "--rdzv-endpoint=127.0.0.1:0",
            "--local-addr=127.0.0.1",
            "--nproc-per-node=2",
            "-m",
            "tests.distributed.test_dqme_reuse",
        ],
        check=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
    )


if __name__ == "__main__":
    from unittest.mock import patch

    import torch

    import flagquantum as fq
    from flagquantum.runtime.evolution import graph, sharded
    from flagquantum.simulation.dynamics.dqme.evolution import PreparedRK4

    d = fq.dynamics
    with fq.distributed(device="cpu", backend="gloo") as ctx:

        def plan(strength):
            return fq.plan(
                d.OpenQuantumSystem(
                    hamiltonian=fq.X(0),
                    coupling=fq.Z(0),
                    bath=d.BosonicBath([strength, 0.1], [1.0, 2.0]),
                ),
                initial_state="0",
                times=[0.0, 0.1, 0.24],
                solver=d.DQME(max_tier=3, shard_hierarchy=True),
            )

        p = plan(0.1)
        q = plan(0.8)
        assert p.shard.part is q.shard.part
        ref = fq.run(p).density_matrices
        assert not torch.allclose(fq.run(q).density_matrices, ref)
        torch.testing.assert_close(fq.run(p).density_matrices, ref)
        assert p._cache.data.generator is not q._cache.data.generator
        # Substitute only the capture boundary. Each rank must enter warmup
        # together even if only rank zero loses its local replay.
        cache = PreparedRK4()

        def capture(step, initial, duration):
            step(initial, duration)
            return step

        with patch.object(graph, "capture_interval", side_effect=capture) as build:
            for iteration in range(3):
                if iteration == 2 and not ctx.rank:
                    cache.replay = None
                actual = sharded.run_shard(
                    p.problem, p.shard, cuda_graph=True, prepared=cache
                )
                torch.testing.assert_close(actual, ref)
                assert build.call_count == (2 if iteration == 2 else 1)
