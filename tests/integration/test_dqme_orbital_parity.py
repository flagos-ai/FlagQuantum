"""Compare compact orbital sectors with full Jordan-Wigner matrix evolution."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.dynamics.dqme.parity import (
    ParityAction,
    ParityLayout,
    pack_operator,
    preserves_parity,
)

pytestmark = pytest.mark.integration
d = fq.dynamics


def orbital_plan(interacting, mixed):
    a, b = fq.Register(1, name="a"), fq.Register(1, name="b")
    f = fq.fermion
    na, nb = f.number(a), f.number(b)
    h = (
        -0.4 * (na + nb) + 0.8 * na * nb
        if interacting
        else 0.25 * na
        - 0.1 * nb
        + 0.18 * (f.create(a) * f.annihilate(b) + f.create(b) * f.annihilate(a))
    )
    items = []
    for x, w in ((a, 0.3), (b, -0.3)):
        bath = d.FermionicBath(
            eta_plus=[0.13 + w * 0.1],
            eta_minus=[0.13 - w * 0.1],
            gamma_plus=[0.8 - 1j * w],
            gamma_minus=[0.8 + 1j * w],
        )
        items.append(d.Interaction(operator=f.annihilate(x), bath=bath))
    if mixed:
        items.append(
            d.Interaction(operator=na - nb, bath=d.BosonicBath([0.07 - 0.03j], [0.9]))
        )
    system = d.OpenQuantumSystem(registers=[a, b], hamiltonian=h, interactions=items)
    ket = torch.tensor([0, 1, 1j, 0], dtype=torch.complex128)
    return fq.plan(
        system,
        solver=d.DQME(max_tier=3),
        times=[0.0, 0.01, 0.05, 0.1],
        initial_state=torch.outer(ket, ket.conj()) / 2,
        outputs=fq.expectation(na * nb),
    )


@pytest.mark.parametrize("interacting", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_orbital_checkpoint(interacting, mixed):
    plan = orbital_plan(interacting, mixed)
    p = plan.problem
    assert p.couplings[1][2, 3] == -1
    assert plan.to_dict()["state_encoding"] == "fermion_parity"
    dense = replace(plan, problem=replace(p, store_hierarchy="all"))
    assert plan.state_bytes * 2 == dense.state_bytes
    ref = fq.run(dense)
    for _ in range(2):
        result = fq.run(plan)
        torch.testing.assert_close(
            result.density_matrices, ref.density_matrices, atol=1e-12, rtol=0
        )
        torch.testing.assert_close(
            result.expectation(), ref.expectation(), atol=1e-12, rtol=0
        )
        torch.testing.assert_close(
            result.checkpoint().blocks, ref.checkpoint().blocks, atol=1e-12, rtol=0
        )
    # Even a small coherence between opposite sectors invalidates packing.
    p.initial[0, 1] = 1e-14
    assert not preserves_parity(p)
    assert plan.to_dict()["state_encoding"] == "dense"
    torch.testing.assert_close(
        fq.run(plan).density_matrices, fq.run(dense).density_matrices
    )


@pytest.mark.parametrize("dim", [4, 8, 16])
def test_complex_orbital_action(dim):
    rng = torch.Generator().manual_seed(35)
    p = orbital_plan(False, True).problem
    cross = torch.tensor([i.bit_count() % 2 for i in range(dim)])
    odd = cross[:, None] != cross[None, :]

    def matrix(change):
        m = torch.randn(dim, dim, dtype=torch.complex128, generator=rng)
        return m.masked_fill(odd != change, 0.0)

    h = matrix(False)
    q = matrix(False)
    p = replace(
        p,
        initial=torch.eye(dim, dtype=h.dtype) / dim,
        hamiltonian=h + h.mH,
        couplings=(matrix(True), matrix(True), q + q.mH),
    )
    assert preserves_parity(p)
    layout = ParityLayout.tiers(p)
    gen = p.generator()
    full = torch.randn(len(layout.bits), dim, dim, dtype=h.dtype, generator=rng)
    full.masked_fill_(odd != layout.bits[:, None, None], 0.0)
    compact = torch.stack(
        [pack_operator(x, bool(bit)) for x, bit in zip(full, layout.bits, strict=True)]
    )
    assert torch.equal(layout.unpack(compact), full)
    actual = layout.unpack(ParityAction(gen, layout)(compact))
    torch.testing.assert_close(actual, gen(full), rtol=0, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("dim", [4, 8, 16])
def test_sector_kernel(dim, dtype):
    pytest.importorskip("triton")
    from flagquantum.simulation.dynamics.dqme.parity import _products
    from flagquantum.simulation.kernels.triton.numerics.dqme import (
        write_sector_products,
    )

    rng = torch.Generator(device="cuda").manual_seed(35)
    state = torch.randn(259, dim * dim // 2, device="cuda", dtype=dtype, generator=rng)
    op = torch.randn(state.size(1), device="cuda", dtype=dtype, generator=rng)
    bits = torch.arange(len(state), device="cuda") % 2 == 1
    for odd in (False, True):
        expected = _products(state, bits, op, odd, False)
        actual = _products(state, bits, op, odd, True)
        torch.testing.assert_close(actual, expected)
        # Non-aligned split and a sparse subset of the received rows.
        n = 113
        rows = torch.tensor([0, 3, 70, 118, 145], device=state.device)
        left = state.new_empty(n + len(rows), state.size(1))
        right = torch.empty_like(left)
        write_sector_products(state[:n], bits, op, dim // 2, odd, left[:n], right[:n])
        write_sector_products(
            state[n:], bits[n:], op, dim // 2, odd, left[n:], right[n:], rows
        )
        for result, ref in zip((left, right), expected, strict=True):
            torch.testing.assert_close(result[:n], ref[:n])
            torch.testing.assert_close(result[n:], ref[n + rows])


def test_sector_traffic_uses_half_blocks_without_two_level_work_floor():
    from flagquantum.runtime.evolution.sharded import select_distribution

    options = dict(
        modes=20,
        tier=6,
        blocks=60460,
        edges=300000,
        block_bytes=256,
        ranks=4,
        cuda=True,
        dense_bytes=10**8,
        budget=None,
        graded=True,
        cuda_graph=True,
    )
    _, _, dense = select_distribution(**options)
    _, _, compact = select_distribution(**options, paired=True)
    assert compact["two_level_projection"] == 0
    assert compact["minimum_work_blocks"] == dense["minimum_work_blocks"]
    for key in ("halo_upper_bytes_per_stage", "ideal_saved_edge_bytes_per_rank"):
        assert compact[key] * 2 == dense[key]


@pytest.mark.parametrize("indices", [[], [1, 2, 0], [8, 4, 6, 4], [2, 7, 3, 7, 0, 5]])
def test_term_source_remapping_preserves_edge_order(indices):
    from flagquantum.simulation.dynamics.dqme.parity import _compact_sources

    owned = 3
    original = torch.tensor(indices, dtype=torch.long)
    mapped, rows = _compact_sources(original, owned)
    assert rows.tolist() == sorted({i - owned for i in indices if i >= owned})
    values = torch.cat((torch.arange(owned), rows + owned))
    assert values[mapped].tolist() == indices
    assert original.tolist() == indices


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize("rank", range(4))
def test_mixed_shard_projects_selected_halos_once(rank):
    pytest.importorskip("triton")
    from flagquantum.simulation.dynamics.dqme.generator import Generator
    from flagquantum.simulation.dynamics.dqme.shard import partition

    p = orbital_plan(False, True).problem
    rng = torch.Generator(device="cuda").manual_seed(38)
    part = partition(p, rank, 4)
    layout = ParityLayout(ParityLayout.build(p, part).bits.cuda())
    gen = Generator(
        p.hamiltonian.cuda(),
        tuple(op.cuda() for op in p.couplings),
        p.mode_counts,
        tuple(x.cuda() for x in p.coefficients),
        p.max_tier,
        domain=part.domain,
        fermionic=p.fermionic,
    )
    state = torch.randn(
        part.domain.total, 8, dtype=p.initial.dtype, device="cuda", generator=rng
    )
    expected = ParityAction(gen, layout).local_derivative(
        state[: part.size], lambda: state[part.size :]
    )
    gen.graded = [term.fuse(part.size, p.initial.cuda()) for term in gen.graded]
    action = ParityAction(gen, layout)
    assert len(action.halos) == 5
    calls = []

    def finish():
        calls.append(True)
        return state[part.size :]

    actual = action.local_derivative(state[: part.size], finish)
    assert calls == [True]
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("world", [4, 8])
def test_orbital_prefix_partition_matches_binary_neighbors(world):
    from flagquantum.simulation.dynamics.dqme.shard import shared_partition

    base = orbital_plan(False, False).problem
    p = replace(
        base,
        mode_counts=(6, 6),
        coefficients=tuple(x.repeat(3) for x in base.coefficients),
    )
    parts = [shared_partition(p, rank, world, align="orbital") for rank in range(world)]
    assert parts[0] is shared_partition(p, 0, world, align="orbital")
    assert parts[0] is not shared_partition(p, 0, world)
    assert parts[0].size < shared_partition(p, 0, world).size
    nodes = [i for i in range(1 << 12) if i.bit_count() <= p.max_tier]
    assert [i for part in parts for i in range(part.start, part.stop)] == list(
        range(len(nodes))
    )
    for rank, part in enumerate(parts):
        assert 65 * len(nodes) <= part.size * world * 100 <= 115 * len(nodes)
        if rank:
            assert nodes[part.start - 1] >> 4 != nodes[part.start] >> 4
        needed = {
            node ^ (1 << bit)
            for node in nodes[part.start : part.stop]
            for bit in range(12)
        }
        for peer, source in enumerate(parts):
            offset = sum(source.outgoing[:rank])
            count = source.outgoing[rank]
            assert count == part.incoming[peer]
            sent = source.indices[offset : offset + count]
            assert [nodes[source.start + j] for j in sent] == (
                sorted(needed.intersection(nodes[source.start : source.stop]))
                if rank != peer
                else []
            )


def test_orbital_partition_falls_back_when_prefix_is_too_large():
    from flagquantum.simulation.dynamics.dqme.shard import _binary_bounds, _bounds

    p = orbital_plan(False, False).problem
    assert _binary_bounds(48, 6, 8) is None
    assert _binary_bounds(24, 6, 2) is None
    assert _bounds(p, 4, "orbital") == _bounds(p, 4, False)
    mixed = orbital_plan(False, True).problem
    assert _bounds(mixed, 4, "orbital") == _bounds(mixed, 4, False)
