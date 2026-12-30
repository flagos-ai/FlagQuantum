"""Real multi-process checks for charge-distributed sweeps."""

from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path
from typing import TypeVar
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from flagquantum.algorithms.many_body.spin import heisenberg_chain_hamiltonian
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian, pauli_term
from flagquantum.simulation.mps import (
    u1,
    u1_jacobi,
    u1_mpo,
    u1_storage,
    u1_stream,
    u1_tiles,
)
from flagquantum.simulation.mps.dmrg import _coefficient, run_dmrg
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.u1_residual import residual_norm_squared
from flagquantum.simulation.mps.u1_routes import route
from flagquantum.simulation.mps.u1_sharded import Exchange, Mesh, Shard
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


def _check_routing(group: dist.ProcessGroup) -> None:
    like = torch.empty((), dtype=torch.complex128)
    mesh = Mesh(group, like, "routing")
    shapes = {0: (1, 1), 1: (2, 3), 2: (3, 1), 3: (1, 2)}
    owners = {0: 0, 1: 0, 2: 1, 3: 1}
    full = {k: like.new_full(shape, k + 1j) for k, shape in shapes.items()}
    local = {k: x for k, x in full.items() if owners[k] == mesh.rank}
    before = mesh.reduced
    # One local read, one remote read, one shared block and one unused block.
    readers = {0: {0}, 1: {1}, 2: {0, 1}}
    result = route(mesh, local, shapes, owners, readers, "probe")
    assert mesh.reduced == before
    assert mesh.transfers["probe_sent_bytes"] == (6 if mesh.rank == 0 else 3) * 16
    assert mesh.transfers["probe_received_bytes"] == (3 if mesh.rank == 0 else 6) * 16
    torch.testing.assert_close(
        result, {k: full[k] for k, v in readers.items() if mesh.rank in v}
    )
    for k in result.keys() & local.keys():
        assert result[k] is local[k]
    calls = mesh.calls
    route(mesh, local, shapes, owners, {k: {v} for k, v in owners.items()}, "probe")
    assert mesh.calls == calls


def test_stream_round_limits_and_reuse() -> None:
    key = ("start", 0)
    peer = ("done", 1)
    src = (0, 0, 0)
    term: u1_stream.Term = (src, src, key, peer, 1.0)
    batch = u1_stream._Round()
    with patch.object(u1_stream, "_TRANSFER_BYTES", 8):
        assert batch.accept(term, 1, [(0, key, 0, 8)])
        # The same reader reuses a resident input, another needs a new send.
        assert batch.accept(term, 1, [(0, key, 0, 8)])
        assert not batch.accept(term, 2, [(0, key, 0, 8)])
        # A new sender cannot exceed the existing reader's input budget.
        assert not batch.accept(term, 1, [(0, peer, 2, 8)])
        # Rejected terms must not consume resources. Routes are independent.
        assert batch.accept(term, 0, [(0, peer, 2, 8)])
        assert batch.accept(term, 1, [(1, peer, 0, 8)])
        assert len(batch.terms) == 4


def _check_streaming(group: dist.ProcessGroup, device: str) -> None:
    # Rectangular matrices force multiple row tiles and repeated output updates.
    like = torch.empty((), device=device, dtype=torch.complex128)
    mesh = Mesh(group, like, "stream")
    bonds = [
        {0: 1},
        {0: 1, 1: 1},
        {0: 1, 1: 2, 2: 1},
        {1: 2, 2: 3},
        {2: 1, 3: 1},
        {3: 1},
    ]
    gen = torch.Generator(device=device).manual_seed(25)
    blocks = [
        {
            (q, p): like.new_empty(n, right[q + p]).normal_(generator=gen)
            for q, n in left.items()
            for p in (0, 1)
            if q + p in right
        }
        for left, right in zip(bonds[:-1], bonds[1:], strict=True)
    ]
    config = MPSConfig(max_bond=8)
    h = heisenberg_chain_hamiltonian(5)
    cores, _ = u1_mpo.compile_mpo(
        [(_coefficient(t.coefficient), t.ops) for t in h.terms], 5
    )
    expected = u1_mpo.Environments(u1.U1State(blocks, bonds, 3, config), cores)
    storage = SweepStorage(u1.U1State(blocks.copy(), bonds, 3, config), cores, mesh)
    with (
        patch.object(u1_storage, "_BATCH_BYTES", 1),
        patch.object(u1_storage, "_PRODUCT_BYTES", 1),
        patch.object(u1_storage, "_CACHE_BYTES", 1),
        patch.object(u1_stream, "_PRODUCT_BYTES", 1),
        patch.object(u1_stream, "_TRANSFER_BYTES", 1),
    ):
        for i in (0, 3, 1, 0):
            torch.testing.assert_close(storage.outside(i), expected.outside(i))
            window = u1.Window(bonds[i], bonds[i + 2])
            shard = Shard(mesh, window)
            assert not u1_stream.should_stream(shard, storage, i)
            if i == 1:
                with patch.object(u1_stream, "_RECEIVE_BYTES", 1):
                    assert u1_stream.should_stream(shard, storage, i)
                    with patch.object(storage, "bind", side_effect=AssertionError):
                        result = shard.solve(storage, i, None, 2, 2, 1e-12)
                    assert math.isfinite(result.residual)
            action = u1_stream.StreamAction(shard, storage, i)
            assert all(len(batch) == 1 for batch in action.batches)
            with patch.object(u1_stream, "_TRANSFER_BYTES", 1 << 20):
                packed = u1_stream.StreamAction(shard, storage, i)
            assert len(packed.batches) == 1 < len(action.batches)
            assert packed.batches[0] == [t for batch in action.batches for t in batch]
            if i == 0:
                assert (0, ("start", 0)) in action.identity
            if i == 3:
                assert (1, ("done", 3)) in action.identity
            reference = u1_mpo.Action(window, expected, i)
            traffic = []
            for _ in range(2):
                x = like.new_empty(window.size).normal_(generator=gen)
                local = like.new_empty(shard.vector.size)
                for key in shard.vector.parts:
                    shard.vector.view(local, key).copy_(window.view(x, key))
                y = action(local)
                before = mesh.transfers["action_sent_bytes"]
                torch.testing.assert_close(packed(local), y)
                traffic.append(mesh.transfers["action_sent_bytes"] - before)
                assert packed.ready == packed.keep
                full = reference(x)
                for key in shard.vector.parts:
                    torch.testing.assert_close(
                        shard.vector.view(y, key), window.view(full, key)
                    )
            assert traffic[1] == 0
            if i == 1:
                assert (
                    mesh.sum(like.real.new_tensor(traffic[0] - traffic[1])).item() > 0
                )
            for layer in storage.left[1:] + storage.right[1:]:
                assert all(x.device.type == "cpu" for x in layer.values())
            storage.invalidate(i)
            expected.invalidate(i)
    assert (mesh.storage["peak_local_host_environment_bytes"] > 0) == like.is_cuda
    assert (
        mesh.sum(like.real.new_tensor(mesh.sent)).item()
        == mesh.sum(like.real.new_tensor(mesh.received)).item()
        > 0
    )
    with patch.object(u1_stream, "_WINDOW_BYTES", 1):
        pair = shard.solve(storage, i, None, 2, 2, 1e-12)
    assert math.isfinite(pair.residual)
    if like.is_cuda:
        assert mesh.storage["peak_local_host_pair_bytes"] > 0
    for j in (i, i + 1):
        torch.testing.assert_close(storage.site(j), blocks[j])
    storage.release()
    assert not storage.left and not storage.right


def _check_storage(group: dist.ProcessGroup) -> None:
    like = torch.empty((), dtype=torch.complex128)
    mesh = Mesh(group, like, "storage")
    config = MPSConfig(max_bond=16)
    original = u1.random_state(8, 4, like, config, torch.Generator().manual_seed(19))
    state = original._validated_layout(8, 4, like, config)
    assert all(
        t is original.blocks[i][k]
        for i, site in enumerate(state.blocks)
        for k, t in site.items()
    )
    h = heisenberg_chain_hamiltonian(8)
    cores, _ = u1_mpo.compile_mpo(
        [(_coefficient(t.coefficient), t.ops) for t in h.terms], 8
    )
    expected = u1_mpo.Environments(original, cores)
    storage = SweepStorage(state, cores, mesh, warm=True)
    assert 0 < state.stored_elements < original.stored_elements
    for i, site in enumerate(state.blocks):
        for bit, block in site.items():
            assert block.data_ptr() != original.blocks[i][bit].data_ptr()
            torch.testing.assert_close(block, original.blocks[i][bit])
    for i in (3, 0, 6, 2):
        reference = expected.outside(i)
        window = u1.Window(original.bonds[i], original.bonds[i + 2])
        shard = Shard(mesh, window)
        reductions = mesh.reduced
        theta = storage.join(i, shard.vector, shard.placement)
        full = window.join(original.blocks[i], original.blocks[i + 1])
        action = Exchange(shard, storage, i)
        local = action(theta)
        target = u1_mpo.Action(window, expected, i)(full)
        assert mesh.reduced == reductions
        for key in shard.local.parts:
            torch.testing.assert_close(
                shard.local.view(theta, key), window.view(full, key)
            )
            torch.testing.assert_close(
                shard.local.view(local, key), window.view(target, key)
            )
        actual = storage.outside(i)
        torch.testing.assert_close(actual, reference)
        # Unique ownership must hold for every block, not just the byte total.
        _check_owners(mesh, original.blocks, state.blocks)
        _check_owners(mesh, expected.left[1:], storage.left[1:])
        _check_owners(mesh, expected.right[1:], storage.right[1:])
        storage.invalidate(i)
        expected.invalidate(i)
    storage.release()
    # A non-eigenstate catches dropped channels even when converged residuals vanish.
    observed = residual_norm_squared(storage, 0.7)
    reference_variance = u1_mpo.variance(original, cores, 0.7)
    assert observed == pytest.approx(reference_variance, rel=1e-12)
    storage.restore()
    assert not storage.left and not storage.right
    torch.testing.assert_close(state.blocks, original.blocks)


def _check_odd_cut(group: dist.ProcessGroup) -> None:
    # Odd lengths have different row counts on the two sides of the cut.
    # A complex state and an imaginary hopping term distinguish T from mH.
    n = 7
    h = Hamiltonian(
        [
            pauli_term(0.75, "Z", 1),
            pauli_term(-0.2, "Z", 6),
            pauli_term(0.6, "XY", (2, 3)),
            pauli_term(-0.6, "YX", (2, 3)),
            pauli_term(0.4, "ZZ", (5, 6)),
        ]
    )
    like = torch.empty((), dtype=torch.complex128)
    state = u1.random_state(
        n, 3, like, MPSConfig(max_bond=16), torch.Generator().manual_seed(25)
    )
    vector = state.to_mps().to_statevector()[0]
    expected = (h.matrix() @ vector - 0.13 * vector).norm().square()
    cores, _ = u1_mpo.compile_mpo(
        [(_coefficient(t.coefficient), t.ops) for t in h.terms], n
    )
    storage = SweepStorage(state, cores, Mesh(group, like, "odd"))
    observed = residual_norm_squared(storage, 0.13)
    assert observed == pytest.approx(float(expected), rel=1e-12)


def test_large_window_plan() -> None:
    # The half-filled 34-site peak window can be planned without allocating it.
    left = {q: math.comb(16, q) for q in range(17)}
    full = u1.Window(left, {q + 1: v for q, v in left.items()})
    costs = {m: math.comb(17, m) ** 2 for m in range(18)}
    owner = {}
    loads = [0] * 8
    for m in sorted(costs, key=lambda m: -costs[m]):
        rank = loads.index(min(loads))
        owner[m] = rank
        loads[rank] += costs[m]
    layout, sizes = u1_tiles.plan(full, owner, loads)
    assert set(layout) == set(full.parts)
    assert sum(sizes) == full.size == math.comb(34, 17)
    assert max(sizes) < 0.6 * max(loads)
    assert len({layout[k] for k in layout if sum(k[:2]) == 8}) > 1
    assert u1_tiles.plan(full, owner, loads) == (layout, sizes)


def test_tile_planner_column_and_fallbacks() -> None:
    # A single incoming charge cannot be split by the first physical bit.
    width = 4096
    area = width**2
    full = u1.Window({0: width}, {0: width, 1: width})
    owners = {0: 0, 1: 1}
    layout, loads = u1_tiles.plan(full, owners, [2 * area, area, 0])
    assert loads == [area] * 3
    assert layout[0, 0, 0] != layout[0, 0, 1]
    # No strict improvement is possible with just two ranks.
    unchanged = {(0, 0, 0): 0, (0, 0, 1): 0, (0, 1, 0): 1}
    assert u1_tiles.plan(full, owners, [2 * area, area]) == (
        unchanged,
        [2 * area, area],
    )
    small = u1.Window({0: 1}, {0: 1, 1: 1})
    assert u1_tiles.plan(small, owners, [2, 1, 0]) == (unchanged, [2, 1, 0])


def _check_tiled(group: dist.ProcessGroup, device: str) -> None:
    h = heisenberg_chain_hamiltonian(4)
    exact = float(torch.linalg.eigvalsh(h.matrix())[0])
    for dtype in (torch.float64, torch.complex128):
        with patch.object(u1_tiles, "_MIN_ELEMENTS", 1):
            result = run_dmrg(
                h,
                n_qubits=4,
                n_particles=2,
                max_bond=4,
                process_group=group,
                device=device,
                dtype=dtype,
                max_sweeps=4,
                krylov_dim=4,
            )
        assert result.converged and result.energy_variance < 1e-16
        assert result.energy == pytest.approx(exact, abs=1e-9)
        data = result.to_dict()
        updates = data["tiled_windows"]
        assert isinstance(updates, int) and updates > 0
        tiles = data["krylov_ownership"]
        assert isinstance(tiles, list)
        assert data["peak_window_elements_by_rank"] == [3, 3]
        assert len({rank for q, p, r, rank in tiles if q + p == 1}) == 2
        memory = data["memory"]
        assert isinstance(memory, dict)
        width = torch.empty((), dtype=dtype).element_size()
        assert memory["peak_local_vector_bytes"] == 3 * width
        if data["rank"] == 0:
            assert memory["peak_local_factor_input_bytes"] == 4 * width
        comm = data["communication"]
        assert isinstance(comm, dict)
        amount = torch.tensor(
            [comm["regroup_sent_bytes"], comm["regroup_received_bytes"]], device=device
        )
        dist.all_reduce(amount, group=group)
        assert amount[0] == amount[1] > 0


@pytest.mark.parametrize("size", [2, 3, 8])
def test_jacobi_pair_coverage(size: int) -> None:
    rounds = u1_jacobi.schedule(size)
    assert len(rounds) == 2 * size - 1
    for prev, cur in zip(rounds[:-1], rounds[1:], strict=True):
        assert all(len(set(a) & set(b)) == 1 for a, b in zip(prev, cur, strict=True))
    for pairs in rounds:
        assert sorted(i for pair in pairs for i in pair) == list(range(2 * size))
    assert len({pair for pairs in rounds for pair in pairs}) == math.comb(2 * size, 2)


def _check_jacobi(group: dist.ProcessGroup) -> None:
    for dtype in (torch.float64, torch.complex128):
        for rows, cols in [(13, 19), (17, 11)]:
            x = torch.randn(
                (rows, cols), dtype=dtype, generator=torch.Generator().manual_seed(71)
            )
            mesh = Mesh(group, x[0, 0], "jacobi")
            solver = u1_jacobi.Jacobi(mesh, rows, cols)
            local = {
                k: x[solver.offsets[k] : solver.offsets[k + 1]]
                for k, r in solver.home.items()
                if r == mesh.rank
            }
            values = solver.solve(local)
            torch.testing.assert_close(
                values, torch.linalg.svdvals(x), atol=1e-11, rtol=1e-11
            )
            traffic = mesh.sum(torch.tensor(mesh.transfers["jacobi_sent_bytes"]))
            # Two ranks keep one stripe per round, including wraparound.
            moved = sum(
                solver.heights[k]
                for curr, nxt in zip(
                    solver.rounds, solver.rounds[1:] + solver.rounds[:1], strict=True
                )
                for old, new in zip(curr, nxt, strict=True)
                for k in set(old) - set(new)
            )
            assert (
                traffic.item()
                == moved * (rows + cols) * x.element_size() * solver.sweeps
            )
            assert solver.pivot < rows
            assert 0 <= solver.residual <= 1e-13
            factors = x.new_zeros((rows, cols + rows))
            for k, t in solver.blocks.items():
                factors[solver.offsets[k] : solver.offsets[k + 1]] = t
            factors = mesh.sum(factors)
            a, q = factors[:, :cols], factors[:, cols:]
            torch.testing.assert_close(
                q @ q.mH, torch.eye(rows, dtype=dtype), atol=1e-11, rtol=1e-11
            )
            torch.testing.assert_close(q @ x, a, atol=1e-11, rtol=1e-11)
            off = a @ a.mH
            off.diagonal().zero_()
            assert float(off.norm() / x.norm().square()) <= 1e-13
            torch.testing.assert_close(
                a @ a.mH,
                torch.diag(a.norm(dim=1).square()).to(dtype),
                atol=1e-10,
                rtol=1e-10,
            )
            with (
                patch.object(u1_jacobi, "_MAX_SWEEPS", 1),
                pytest.raises(RuntimeError, match="did not converge"),
            ):
                solver.solve(local)
            failure = (
                torch.linalg.LinAlgError("forced")
                if mesh.rank == 0
                else torch.linalg.eigh
            )
            with (
                patch("torch.linalg.eigh", side_effect=failure),
                pytest.raises(RuntimeError, match="pivot eigensolve failed"),
            ):
                solver.solve(local)


def _worker(rank: int, url: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=url, timeout=timedelta(seconds=45)
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        _check_jacobi(group)
        _check_tiled(group, "cpu")
        _check_routing(group)
        _check_split(group)
        _check_storage(group)
        _check_streaming(group, "cpu")
        _check_odd_cut(group)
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
            balance = torch.tensor(
                sum(v for key, v in comm.items() if key.endswith("_sent_bytes"))
                - sum(v for key, v in comm.items() if key.endswith("_received_bytes"))
            )
            dist.all_reduce(balance)
            assert int(balance) == 0
        from benchmarks.runners.tn.dmrg_u1_window import _initial_state

        warm = _initial_state(4, "cpu", torch.float64)
        real = run_dmrg(
            h,
            n_qubits=6,
            n_particles=3,
            dtype=torch.float64,
            initial_state=warm,
            process_group=group,
            max_bond=8,
            krylov_dim=4,
        )
        assert isinstance(real.state, u1.U1State)
        assert real.converged and real.energy_variance < 1e-16
        assert real.energy == pytest.approx(-9.974308535551707, abs=1e-9)
        assert all(
            x.dtype == torch.float64
            for site in real.state.blocks
            for x in site.values()
        )
        assert real.precision == "float64"
        memory = real.to_dict()["memory"]
        assert isinstance(memory, dict) and memory["peak_local_vector_bytes"] % 8 == 0
        with pytest.raises(ValueError, match="explicit split driver"):
            run_dmrg(
                h, n_qubits=6, n_particles=3, process_group=group, svd_driver="auto"
            )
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
        with pytest.raises(ValueError, match="real Hamiltonian"):
            run_dmrg(
                chiral,
                n_qubits=6,
                n_particles=2,
                dtype=torch.float64,
                process_group=group,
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


@pytest.mark.parametrize("bond", [8, 16, 32])
def test_compact_real_start(bond: int) -> None:
    from benchmarks.runners.tn.dmrg_u1_window import _initial_state

    real = _initial_state(bond, "cpu", torch.float64)
    reference = _initial_state(bond, "cpu", torch.complex128)
    torch.testing.assert_close(
        real.to_mps().to_statevector().to(torch.complex128),
        reference.to_mps().to_statevector(),
    )
    for site in real.blocks:
        for block in site.values():
            assert (
                block.untyped_storage().nbytes()
                <= 2 * max(block.shape) * block.element_size()
            )


def test_real_path_requires_group() -> None:
    h = heisenberg_chain_hamiltonian(4)
    with pytest.raises(ValueError, match="sharded"):
        run_dmrg(h, n_qubits=4, n_particles=2, dtype=torch.float64)


def test_halo_placement_counts_distinct_readers() -> None:
    window = u1.Window({0: 1, 1: 1}, {1: 1, 2: 1})
    a, b, c, d, e, f = window.parts
    placement = {a: 0, b: 1, c: 1, d: 2, e: 2, f: 2}
    links = {a: {b, c}, b: {a}, c: {a}, d: {e, f}}
    loads = [1, 2, 3]
    saved = u1_tiles.improve_halo(window, placement, loads, links)
    assert saved == 3
    assert placement[a] == placement[b] == placement[c]
    assert max(loads) == 3 and sum(loads) == window.size


def test_halo_swap_when_all_ranks_are_full() -> None:
    window = u1.Window({0: 1, 1: 1}, {1: 1, 2: 1})
    a, b, c, d, e, f = window.parts
    placement = {a: 0, b: 0, c: 1, d: 0, e: 1, f: 1}
    loads = [3, 3]
    links = {k: set(group) - {k} for group in ((a, b, c), (d, e, f)) for k in group}
    assert u1_tiles.improve_halo(window, placement, loads, links) == 6
    assert loads == [3, 3]
    assert (
        placement[a]
        == placement[b]
        == placement[c]
        != placement[d]
        == placement[e]
        == placement[f]
    )


def _check_panels(group: dist.ProcessGroup) -> None:
    window = u1.Window({0: 72, 1: 80}, {1: 72, 2: 80})
    for dtype in (torch.float64, torch.complex128):
        x = torch.randn(
            window.size,
            device="cuda",
            dtype=dtype,
            generator=torch.Generator(device="cuda").manual_seed(13),
        )
        x = x / x.norm()
        mesh = Mesh(group, x[0], "panels")
        for reverse in (False, True):
            with patch.object(u1_tiles, "_MIN_ELEMENTS", 1):
                shard = Shard(mesh, window)
            assert shard.tiled
            vector = torch.cat([x[window.parts[k]] for k in shard.vector.parts])
            counts: dict[str, int] = {}
            a, b, bond, loss = shard.split(
                vector, 129, 0.0, reverse, counts, driver="gram_eigh_fp64"
            )
            aa, bb, expected, discarded = window.split(x, 129, 0.0, reverse)
            assert counts == {"u1_gram_eigh_fp64": 1}
            assert bond == expected and loss == pytest.approx(discarded, abs=1e-10)
            assert mesh.panel_charges == 1 + int(reverse)
            torch.testing.assert_close(
                mesh.sum(window.join(a, b)), window.join(aa, bb), atol=1e-10, rtol=1e-9
            )
        assert (
            mesh.transfers["panel_gram_sent_bytes"]
            + mesh.transfers["panel_gram_received_bytes"]
            == 2 * 152**2 * x.element_size()
        )
        # Only the owner fails. Both ranks must fall back together.
        with patch("torch.linalg.eigh", side_effect=torch.linalg.LinAlgError("forced")):
            a, b, bond, loss = shard.split(
                vector, 129, 0.0, True, {}, driver="gram_eigh_fp64"
            )
        assert mesh.panel_retries == 1
        assert bond == expected and loss == pytest.approx(discarded, abs=1e-10)
        torch.testing.assert_close(
            mesh.sum(window.join(a, b)), window.join(aa, bb), atol=1e-10, rtol=1e-9
        )


def _check_jacobi_split(group: dist.ProcessGroup) -> None:
    window = u1.Window({0: 71, 1: 80}, {1: 75, 2: 85})
    for dtype in (torch.float64, torch.complex128):
        x = torch.randn(
            window.size,
            device="cuda",
            dtype=dtype,
            generator=torch.Generator(device="cuda").manual_seed(54),
        )
        x = x / x.norm()
        mesh = Mesh(group, x[0], "jacobi split")
        for reverse in (False, True):
            with patch.object(u1_tiles, "_MIN_ELEMENTS", 1):
                shard = Shard(mesh, window)
            assert shard.tiled
            vector = torch.cat([x[window.parts[k]] for k in shard.vector.parts])
            with patch.object(u1_jacobi, "_LOCAL_LIMIT", 128):
                a, b, bond, loss = shard.split(
                    vector, 129, 0.0, reverse, {}, driver="gram_eigh_fp64"
                )
            aa, bb, expected, discarded = window.split(x, 129, 0.0, reverse)
            assert bond == expected and loss == pytest.approx(discarded, abs=1e-10)
            assert mesh.jacobi_charges == 1 + int(reverse)
            assert mesh.panel_charges == 0
            torch.testing.assert_close(
                mesh.sum(window.join(a, b)), window.join(aa, bb), atol=1e-10, rtol=1e-9
            )
        assert mesh.transfers["jacobi_sent_bytes"] > 0
        assert mesh.jacobi_pivot <= 80


def _cuda_split_worker(rank: int, url: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=2,
        init_method=url,
        timeout=timedelta(seconds=90),
        device_id=torch.device("cuda", rank),
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        _check_streaming(group, "cuda")
        _check_tiled(group, "cuda")
        _check_panels(group)
        _check_jacobi_split(group)
        from benchmarks.runners.tn.dmrg_u1_split import measure

        mesh = Mesh(group, torch.empty((), dtype=torch.float64, device="cuda"), "audit")
        with patch.object(u1_jacobi, "_LOCAL_LIMIT", 160):
            audit = measure(mesh, 512)
        assert audit["stage"] == "synthetic_center_split_only"
        assert audit["distribution_semantics"] == "sharded_across_ranks"
        assert not audit["scalability_claim_allowed"] and "energy" not in audit
        assert audit["final_bond"] == 512 and audit["jacobi_charges"] == 3
        assert audit["peak_window_elements"] == math.comb(20, 10)
        # The two ranks own different shapes, and reversing the sweep
        # exchanges the tall and wide projection cases.
        window = u1.Window({0: 135, 1: 145}, {1: 140, 2: 150})
        for dtype in (torch.float64, torch.complex128):
            x = torch.randn(
                window.size,
                device="cuda",
                dtype=dtype,
                generator=torch.Generator(device="cuda").manual_seed(31),
            )
            x = x / x.norm()
            mesh = Mesh(group, x[0], "projection")
            for move_left in (False, True):
                shard = Shard(mesh, window)
                local = torch.cat([x[window.parts[k]] for k in shard.local.parts])
                counts: dict[str, int] = {}
                a, b, bond, loss = shard.split(
                    local, 251, 0.0, move_left, counts, driver="gram_eigh_fp64"
                )
                aa, bb, expected, discarded = window.split(x, 251, 0.0, move_left)
                assert counts == {"u1_gram_eigh_fp64": 1}
                assert bond == expected
                assert loss == pytest.approx(discarded, abs=1e-11)
                torch.testing.assert_close(
                    mesh.sum(window.join(a, b)),
                    window.join(aa, bb),
                    atol=1e-10,
                    rtol=1e-9,
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.distributed_accel
@pytest.mark.skipif(
    not dist.is_nccl_available() or torch.cuda.device_count() < 2,
    reason="requires two CUDA devices and NCCL",
)
def test_cuda_projected_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    mp.spawn(_cuda_split_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)
