"""Verify cache ownership and collective replay decisions with a real Gloo group."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.distributed
@pytest.mark.distributed_cpu
def test_shard_reuse():
    _run_workers("gloo")


@pytest.mark.distributed_accel
@pytest.mark.gpu
def test_retained_nccl_graph_scope_exit():
    import torch

    if torch.cuda.device_count() < 2 or not torch.distributed.is_nccl_available():
        pytest.skip("requires two CUDA devices with NCCL")
    _run_workers("nccl")


def _retained_nccl_results():
    import torch

    import flagquantum as fq

    d = fq.dynamics
    with fq.distributed(device="cuda", backend="nccl"):
        site = fq.Register(1, name="dot")
        rates = list(range(1, 7))
        model = d.OpenQuantumSystem(
            registers=[site],
            hamiltonian=fq.fermion.number(site),
            coupling=fq.fermion.annihilate(site),
            bath=d.FermionicBath(
                eta_plus=[0.12] * 6,
                eta_minus=[0.11] * 6,
                gamma_plus=rates,
                gamma_minus=rates,
            ),
        )
        plan = fq.plan(
            model,
            initial_state={site: 1},
            times=[0.0, 0.01, 0.04],
            solver=d.DQME(max_tier=6, shard_hierarchy=True, cuda_graph=True),
        )
        first = fq.run(plan)
        second = fq.run(plan)
        assert plan._cache.data.replay is not None

    assert plan._cache.data.replay is None
    torch.testing.assert_close(first.density_matrices, second.density_matrices)


def _run_workers(backend):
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
            backend,
        ],
        check=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["nccl"]:
        _retained_nccl_results()
        sys.exit(0)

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
            return step, step(initial, duration)

        comm = p.shard.summary(cuda_graph=True)["communication"]
        assert comm["warmup_exchanges"] == 8
        assert comm["exchanges"] == comm["exchanges_on_graph_reuse"] == 16
        with (
            patch.object(graph, "capture_interval", side_effect=capture) as build,
            patch.object(
                torch.distributed,
                "all_to_all_single",
                wraps=torch.distributed.all_to_all_single,
            ) as exchanges,
        ):
            for iteration in range(3):
                if iteration == 2 and not ctx.rank:
                    cache.replay = None
                actual = sharded.run_shard(
                    p.problem, p.shard, cuda_graph=True, prepared=cache
                )
                assert exchanges.call_count == (iteration + 1) * comm["exchanges"]
                torch.testing.assert_close(actual, ref)
                assert build.call_count == (2 if iteration == 2 else 1)

        # Verify actual wire shapes, including the dense fallback for an
        # arbitrarily small coherence. Reference execution never exchanges.
        dot = fq.Register(1, name="dot")
        n = fq.fermion.number(dot)
        system = d.OpenQuantumSystem(
            registers=[dot],
            hamiltonian=0.25 * n,
            interactions=[
                d.Interaction(operator=n, bath=d.BosonicBath([0.1], [0.8])),
                d.Interaction(
                    operator=fq.fermion.annihilate(dot),
                    bath=d.FermionicBath(
                        eta_plus=[0.2, 0.1],
                        eta_minus=[0.1, 0.05],
                        gamma_plus=[0.8, 1.1 - 0.2j],
                        gamma_minus=[0.8, 1.1 + 0.2j],
                    ),
                ),
            ],
        )
        for coherence in (0.0, 1e-14, 0.2):
            inputs = dict(
                initial_state=torch.tensor(
                    [[0.8, coherence], [coherence, 0.2]], dtype=torch.complex128
                ),
                times=[0.0, 0.07, 0.15, 0.25],
            )
            ref = fq.run(system, solver=d.DQME(max_tier=3), **inputs)
            p = fq.plan(
                system, solver=d.DQME(max_tier=3, shard_hierarchy=True), **inputs
            )
            info = p.to_dict()
            wire = 64 if coherence else 32
            assert info["halo_block_bytes"] == wire
            assert info["halo_encoding"] == ("dense" if coherence else "fermion_parity")
            with patch.object(
                torch.distributed,
                "all_to_all_single",
                wraps=torch.distributed.all_to_all_single,
            ) as exchange:
                actual = fq.run(p)
                assert (
                    sum(call.args[1].nbytes for call in exchange.call_args_list)
                    == info["communication"]["send_bytes"]
                    > 0
                )
            torch.testing.assert_close(
                actual.density_matrices, ref.density_matrices, atol=1e-12, rtol=0
            )
            if not coherence:
                p.problem.initial[0, 1] = 0.1
                with pytest.raises(ValueError, match="parity changed"):
                    fq.run(p)

        # Coherences between the two singly occupied states stay in one sector.
        a, b = fq.Register(1, name="a"), fq.Register(1, name="b")
        f = fq.fermion
        model = d.OpenQuantumSystem(
            registers=[a, b],
            hamiltonian=0.3
            * (f.create(a) * f.annihilate(b) + f.create(b) * f.annihilate(a))
            + 0.5 * f.number(a) * f.number(b),
            interactions=[
                d.Interaction(
                    operator=f.annihilate(x),
                    bath=d.FermionicBath(
                        eta_plus=[0.2],
                        eta_minus=[0.1],
                        gamma_plus=[1.0],
                        gamma_minus=[1.0],
                    ),
                )
                for x in (a, b)
            ],
        )
        inputs = dict(initial_state={a: 1, b: 0}, times=[0.0, 0.07, 0.2])
        dense = fq.run(
            model, solver=d.DQME(max_tier=3, store_hierarchy="all"), **inputs
        )
        compact = fq.run(
            model, solver=d.DQME(max_tier=3, shard_hierarchy=True), **inputs
        )
        info = compact.plan.to_dict()
        assert info["halo_block_bytes"] == 128
        assert info["state_encoding"] == "fermion_parity"
        assert compact.density_matrices[-1, 1, 2].abs() > 0.01
        torch.testing.assert_close(
            compact.density_matrices, dense.density_matrices, atol=1e-12, rtol=0
        )
        assert cache.replay is not None
    # Keep the plan, cache and result alive across transport teardown.
    assert cache.replay is None
    assert cache.generator is not None
    torch.testing.assert_close(
        compact.density_matrices, dense.density_matrices, atol=1e-12, rtol=0
    )
