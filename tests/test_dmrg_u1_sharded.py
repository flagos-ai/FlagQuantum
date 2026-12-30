"""Real multi-process checks for charge-distributed sweeps."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import TypeVar

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from flagquantum.algorithms.many_body.spin import heisenberg_chain_hamiltonian
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian, pauli_term
from flagquantum.simulation.mps import u1, u1_mpo
from flagquantum.simulation.mps.dmrg import _coefficient, run_dmrg
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.u1_sharded import Mesh, Shard
from flagquantum.simulation.mps.u1_storage import SweepStorage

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
        assert all(shard.owner[q + p] == mesh.rank for q, p in a)
        assert all(shard.owner[q] == mesh.rank for q, p in b)
        result = window.join(a, b) if a else torch.zeros_like(x)
        torch.testing.assert_close(mesh.sum(result), window.join(c, d))


_Key = TypeVar("_Key")


def _check_owners(
    mesh: Mesh,
    full: list[dict[_Key, torch.Tensor]],
    local: list[dict[_Key, torch.Tensor]],
) -> None:
    flags = torch.tensor(
        [int(k in b) for a, b in zip(full, local, strict=True) for k in a]
    )
    assert torch.all(mesh.sum(flags) == 1)
    for layer in local:
        for x in layer.values():
            assert x.untyped_storage().nbytes() == x.numel() * x.element_size()


def _check_storage(group: dist.ProcessGroup) -> None:
    like = torch.empty((), dtype=torch.complex128)
    mesh = Mesh(group, like, "storage")
    config = MPSConfig(max_bond=16)
    original = u1.random_state(8, 4, like, config, torch.Generator().manual_seed(19))
    state = original.copy_for_sweep(8, 4, like, config)
    mesh.synchronize_start(state)
    h = heisenberg_chain_hamiltonian(8)
    cores, _ = u1_mpo.compile_mpo(
        [(_coefficient(t.coefficient), t.ops) for t in h.terms], 8
    )
    expected = u1_mpo.Environments(original, cores)
    storage = SweepStorage(state, cores, mesh)
    assert 0 < state.stored_elements < original.stored_elements
    for i in (3, 0, 6, 2):
        reference = expected.outside(i)
        actual = storage.outside(i)
        torch.testing.assert_close(actual, reference)
        # Unique ownership must hold for every block, not just the byte total.
        _check_owners(mesh, original.blocks, state.blocks)
        _check_owners(mesh, expected.left[1:], storage.left[1:])
        _check_owners(mesh, expected.right[1:], storage.right[1:])
        storage.invalidate(i)
        expected.invalidate(i)
    storage.finish()
    assert not storage.left and not storage.right
    torch.testing.assert_close(state.blocks, original.blocks)


def _worker(rank: int, url: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=url, timeout=timedelta(seconds=45)
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        _check_split(group)
        _check_storage(group)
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
            memory = data["memory"]
            assert isinstance(memory, dict)
            for kind in ("mps", "environment"):
                local = memory[f"local_{kind}_bytes_at_global_peak"]
                total = memory[f"peak_global_{kind}_bytes"]
                count = torch.tensor(local)
                dist.all_reduce(count)
                assert int(count) == total
                assert local <= memory[f"peak_local_{kind}_bytes"]
                if k == 3:
                    assert 0 < local < total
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
