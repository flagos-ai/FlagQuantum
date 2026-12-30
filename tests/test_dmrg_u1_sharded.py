"""Real multi-process checks for charge-distributed sweeps."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from flagquantum.algorithms.many_body.spin import heisenberg_chain_hamiltonian
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian, pauli_term
from flagquantum.simulation.mps import u1
from flagquantum.simulation.mps.dmrg import run_dmrg
from flagquantum.simulation.mps.u1_sharded import Mesh, Shard

pytestmark = pytest.mark.integration


def _check_split(group: dist.ProcessGroup) -> None:
    # Repeated singular values exercise the shared stable tie break.
    x = torch.tensor([1, 0, 0, 1, 1, 1], dtype=torch.complex128)
    mesh = Mesh(group, x[0], "split")
    window = u1.Window({0: 1, 1: 1}, {1: 1, 2: 1})
    for left in (True, False):
        shard = Shard(mesh, window)
        local = torch.cat([x[window.parts[k]] for k in shard.local.parts])
        a, b, bond, loss = shard.split(local, 2, 0.1, left, {})
        c, d, reference, error = window.split(x, 2, 0.1, left)
        assert bond == reference and loss == pytest.approx(error)
        torch.testing.assert_close(window.join(a, b), window.join(c, d))


def _worker(rank: int, url: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=url, timeout=timedelta(seconds=45)
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        _check_split(group)
        h = heisenberg_chain_hamiltonian(6)
        for k in (0, 3, 6):
            r = run_dmrg(
                h,
                n_qubits=6,
                n_particles=k,
                process_group=group,
                max_sweeps=4,
                krylov_dim=8,
            )
            mask = torch.tensor([i.bit_count() == k for i in range(64)])
            exact = torch.linalg.eigvalsh(h.matrix()[mask][:, mask])[0]
            assert r.energy == pytest.approx(float(exact), abs=1e-9)
            assert r.converged and r.energy_variance < 1e-16
            assert isinstance(r.state, u1.U1State)
            assert r.state.to_mps().mixed_canonical_residual() < 1e-10
            data = r.to_dict()
            assert data["distribution_semantics"] == "sharded_across_ranks"
            assert not data["scalability_claim_allowed"] and data["blockers"]
            assert data["world_size"] == data["local_world_size"] == 2
            assert data["node_count"] == 1 and data["rank"] == rank
            assert data["peak_window_elements_by_rank"] == (
                [10, 10] if k == 3 else [1, 0]
            )
            comm = data["communication"]
            assert isinstance(comm, dict)
            assert (comm["halo_sent_bytes"] > 0) == (k == 3)
        # Both ranks begin with the same valid layout but different gauges.
        # Rank zero supplies a single shared warm start.
        chiral = Hamiltonian(
            [pauli_term(0.5, "I", 0)]
            + [
                pauli_term(c, op, (i, i + 1))
                for i in range(5)
                for c, op in [(1, "XX"), (1, "YY"), (0.2, "XY"), (-0.2, "YX")]
            ]
        )
        initial = run_dmrg(h, n_qubits=6, n_particles=2, max_sweeps=1, cutoff=0).state
        assert isinstance(initial, u1.U1State)
        if rank:
            for block in initial.blocks[0].values():
                block.neg_()
        resumed = run_dmrg(
            chiral,
            n_qubits=6,
            n_particles=2,
            initial_state=initial,
            process_group=group,
        )
        sector = torch.tensor([i.bit_count() == 2 for i in range(64)])
        expected = torch.linalg.eigvalsh(chiral.matrix()[sector][:, sector])[0]
        assert resumed.energy == pytest.approx(float(expected), abs=1e-9)
        assert resumed.energy_variance < 1e-16
        with pytest.raises(ValueError, match="agree"):
            run_dmrg(h, n_qubits=6, n_particles=rank, process_group=group)
        with pytest.raises(ValueError, match="requires"):
            run_dmrg(h, n_qubits=6, process_group=group)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")
def test_sharded_sweeps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    mp.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)
