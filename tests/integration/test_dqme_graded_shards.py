"""Compare arbitrary batched hierarchical states across the two public orderings."""

from itertools import combinations, combinations_with_replacement

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.dynamics.dqme.generator import Generator
from flagquantum.simulation.dynamics.dqme.shard import partition

pytestmark = pytest.mark.integration
d = fq.dynamics


@pytest.mark.parametrize(
    "world,tier,mixed",
    [(3, 1, False), (5, 3, False), (8, 6, False), (3, 2, True), (7, 4, True)],
)
@pytest.mark.parametrize("align", [False, True])
def test_prefix_matches_tier_generator(world, tier, mixed, align):
    a, b = fq.Register(1, name="a"), fq.Register(1, name="b")
    lead = d.LorentzianBath(
        coupling=0.4, bandwidth=1.1, temperature=0.7, center=0.3
    ).decompose("matsubara", order=0)
    items = [
        d.Interaction(operator=fq.fermion.annihilate(x), bath=lead) for x in (a, b)
    ]
    if mixed:
        items.insert(
            1,
            d.Interaction(
                operator=fq.fermion.number(a),
                bath=d.BosonicBath([0.2 + 0.1j, 0.3], [0.9, 1.3]),
            ),
        )
    system = d.OpenQuantumSystem(
        registers=[a, b], hamiltonian=0.25 * fq.fermion.number(a), interactions=items
    )
    p = fq.plan(
        system,
        solver=d.DQME(max_tier=tier),
        initial_state={a: 0, b: 1},
        times=[0.0, 0.01],
    ).problem
    even = [2, 3] if mixed else []
    odd = [0, 1, 4, 5] if mixed else list(range(4))
    nodes = [
        occupied + repeated
        for depth in range(tier + 1)
        for k in range(min(depth, len(odd)) + 1)
        for occupied in combinations(odd, k)
        for repeated in combinations_with_replacement(even, depth - k)
    ]
    assert len(nodes) == p.auxiliary_count
    order = sorted(
        range(len(nodes)),
        key=lambda i: tuple(nodes[i].count(j) for j in range(len(even) + len(odd))),
    )
    states = torch.randn((len(nodes), 2, 4, 4), dtype=torch.complex128)
    expected = p.generator()(states)[order]
    inputs = states[order]
    parts = [partition(p, i, world, align=align) for i in range(world)]
    directed = 0
    for rank, part in enumerate(parts):
        rows = []
        for peer, other in enumerate(parts):
            assert part.incoming[peer] == other.outgoing[rank]
            start = sum(other.outgoing[:rank])
            rows.extend(
                other.start + j
                for j in other.indices[start : start + part.incoming[peer]]
            )
        assert rows == sorted(set(rows))
        directed += sum(int((x[:, :2] < part.size).sum()) for x in part.domain.edges)
        g = Generator(
            p.hamiltonian,
            p.couplings,
            p.mode_counts,
            p.coefficients,
            p.max_tier,
            p.collapse,
            part.domain,
            fermionic=p.fermionic,
        )
        full = torch.cat((inputs[part.start : part.stop], inputs[rows]))
        torch.testing.assert_close(
            g(full), expected[part.start : part.stop], atol=1e-12, rtol=0
        )
    assert directed == 2 * p.edge_count


def test_capacity_of_binary_shards():
    from flagquantum.errors import PlanningError
    from flagquantum.runtime.evolution.tiers import TierSearch

    search = TierSearch(1e-6, 16, False)
    assert search.for_shards(0, 12, 4).start == 3
    with pytest.raises(PlanningError, match="binary hierarchy capacity"):
        search.for_shards(0, 5, 2)


def test_pade_order_changes_two_modes_for_each_lead():
    from flagquantum.runtime.evolution.accuracy import AccuracyPolicy, mode_limits

    # At order two each Lorentzian has six modes and a Drude bath has three.
    policy = AccuracyPolicy(1e-5, (), (0, 1), 5)
    assert mode_limits((6, 3, 2), (True, False, True), policy) == (2, 6, 6, 14)


def test_aligned_vacuum_prefix_keeps_partition_cache_separate():
    from flagquantum.simulation.dynamics.dqme.shard import shared_partition

    dot = fq.Register(1, name="dot")
    bath = d.FermionicBath(
        eta_plus=[0.2] * 5,
        eta_minus=[0.1] * 5,
        gamma_plus=list(range(1, 6)),
        gamma_minus=list(range(1, 6)),
    )
    model = d.OpenQuantumSystem(
        registers=[dot],
        hamiltonian=fq.fermion.number(dot),
        coupling=fq.fermion.annihilate(dot),
        bath=bath,
    )
    p = fq.plan(
        model, solver=d.DQME(max_tier=3), initial_state={dot: 0}, times=[0.0, 0.1]
    ).problem
    equal = shared_partition(p, 0, 4)
    aligned = shared_partition(p, 0, 4, align=True)
    assert aligned is shared_partition(p, 0, 4, align=True)
    assert aligned is not equal
    assert aligned.size == 42 < equal.size
    assert aligned.domain.total < equal.domain.total
