"""Selection and numerical agreement for full and Hermitian hierarchies."""

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, PlanningError
from flagquantum.simulation.dynamics.integrators.adaptive import adaptive_interval

pytestmark = pytest.mark.integration
d = fq.dynamics


def plan(*, compression=None, budget=None, method="auto", bath=None, integrator=None):
    model = d.OpenQuantumSystem(
        hamiltonian=fq.X(0) + 0.3 * fq.Z(0),
        coupling=fq.Z(0),
        bath=bath if bath is not None else d.BosonicBath([0.12 - 0.04j], [1.2]),
    )
    return fq.plan(
        model,
        initial_state="0",
        times=[0.0, 0.1, 0.2],
        solver=d.DQME(
            tolerance=1e-5,
            tier_limit=4,
            compression=compression,
            integrator=integrator,
            store_hierarchy="all",
        ),
        options=fq.ExecutionOptions(method=method, memory_limit_bytes=budget),
    )


def test_budget_selects_packing_only_when_needed():
    dense = fq.run(plan())
    full = dense.plan.minimum_bytes
    default = plan(budget=full)
    assert default.to_dict()["dense_cap_bytes"] == full
    assert default.problem.compression is None
    assert default.problem.method == "krylov-exponential"
    packed = plan(budget=full - 1)
    assert packed.to_dict()["selection_reason"] == "dense_cap_exceeds_budget"
    assert packed.problem.compression == "hermitian"
    assert packed.problem.method == "runge-kutta"
    result = fq.run(packed)
    assert result.convergence.converged
    assert result.plan.state_bytes * 2 == dense.plan.state_bytes
    assert result.plan.minimum_bytes <= full - 1
    torch.testing.assert_close(
        result.density_matrices, dense.density_matrices, atol=1e-6, rtol=0
    )
    with pytest.raises(PlanningError, match="memory_limit_bytes"):
        fq.run(plan(method="density_matrix", budget=full - 1))
    with pytest.raises(PlanningError, match="memory_limit_bytes"):
        fq.run(plan(budget=result.plan.minimum_bytes - 1))


def test_hermitian_matches_complex_norm_snapshots_and_gradient():
    energy = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    bath = d.DrudeLorentzBath(reorganization_energy=energy, cutoff=1.0, temperature=0.5)
    dense = fq.run(plan(bath=bath, integrator="runge-kutta"))
    packed = fq.run(plan(bath=bath, compression="hermitian"))
    assert dense.convergence.converged and packed.convergence.converged
    assert (
        dense.convergence.accuracy.bath_order == packed.convergence.accuracy.bath_order
    )
    assert (
        dense.rk4.accepted == packed.rk4.accepted
        and dense.rk4.rejected == packed.rk4.rejected
    )
    assert dense.rk4.estimated_error == pytest.approx(
        packed.rk4.estimated_error, abs=1e-14
    )
    for t in dense.times:
        torch.testing.assert_close(
            packed.checkpoint(t=t).blocks,
            dense.checkpoint(t=t).blocks,
            rtol=0,
            atol=1e-12,
        )

    def gradient(r):
        return torch.autograd.grad(r.probabilities[-1, 0], energy)[0]

    torch.testing.assert_close(gradient(dense), gradient(packed), rtol=0, atol=1e-11)


def test_complex_rates_and_explicit_methods():
    bath = d.BosonicBath([0.1, 0.1], [1 + 0.25j, 1 - 0.25j])
    assert plan(bath=bath, budget=10000).problem.compression is None
    with pytest.raises(CapabilityError, match="real bath"):
        plan(bath=bath, compression="hermitian")
    with pytest.raises(CapabilityError, match="runge-kutta"):
        plan(compression="hermitian", integrator="krylov-exponential")
    assert (
        plan(integrator="krylov-exponential", budget=1000).problem.compression is None
    )


def test_adaptive_retry_uses_group_decision_even_when_local_error_is_zero():
    calls = []

    def norm(delta):
        calls.append(delta)
        return delta.new_tensor(1.0) if len(calls) == 1 else delta.abs().amax()

    _, stats = adaptive_interval(
        lambda _, x: x * 0,
        torch.ones(2),
        None,
        torch.tensor(0.1),
        1e-6,
        error_norm=norm,
    )
    assert stats.rejected == 1 and stats.accepted == 2 and len(calls) == 3


@pytest.mark.parametrize("ranks", [2, 4, 8])
def test_distribution_crossover_and_storage_priority(ranks):
    from math import comb

    from flagquantum.runtime.evolution.sharded import select_distribution

    def choose(modes, tier, *, budget=None):
        return select_distribution(
            modes=modes,
            tier=tier,
            blocks=comb(modes + tier, tier),
            edges=modes * comb(modes + tier - 1, tier - 1),
            block_bytes=256,
            ranks=ranks,
            cuda=True,
            dense_bytes=1000000,
            budget=budget,
        )

    for tier in (4, 5, 6):
        assert choose(13, tier)[:2] == (False, "small_hierarchy")
    for tier in (7, 8, 9):
        assert choose(13, tier)[:2] == (True, "large_hierarchy")
    assert choose(13, 5, budget=999999)[:2] == (True, "local_storage_exceeds_budget")
    if ranks > 2:
        assert choose(1, 1, budget=999999)[:2] == (
            False,
            "insufficient_blocks_for_ranks",
        )
    # A one-mode chain only exchanges the two directions of each cut.
    assert choose(1, 50000)[2]["halo_upper_bytes_per_stage"] == 512 * (ranks - 1)
    if ranks == 8:
        assert choose(300, 2)[:2] == (False, "halo_bound_exceeds_savings")


def test_fixed_tier_auto_respects_budget_and_explicit_choices():
    def prepare(method, limit=None, **kwargs):
        return fq.plan(
            d.OpenQuantumSystem(
                hamiltonian=fq.X(0),
                coupling=fq.Z(0),
                bath=d.BosonicBath([0.12 - 0.04j], [1.2]),
            ),
            initial_state="0",
            times=[0, 0.01],
            solver=d.DQME(max_tier=4, store_hierarchy="all", **kwargs),
            options=fq.ExecutionOptions(method=method, memory_limit_bytes=limit),
        )

    dense = prepare("density_matrix")
    limit = dense.minimum_bytes - 1
    auto = prepare("auto", limit)
    assert auto.problem.compression == "hermitian"
    assert auto.to_dict()["dense_cap_bytes"] == dense.minimum_bytes
    torch.testing.assert_close(
        fq.run(auto).checkpoint().blocks, fq.run(dense).checkpoint().blocks
    )
    with pytest.raises(PlanningError):
        prepare("density_matrix", limit)
    assert prepare("auto", compression="hermitian").selection_reason is None


def test_auto_width_uses_gradient_cost_traffic_and_scope(monkeypatch):
    from dataclasses import replace
    from math import comb
    from types import SimpleNamespace

    from flagquantum.runtime.evolution import sharded

    ctx = SimpleNamespace(world_size=8, node_count=1, backend="nccl")
    monkeypatch.setattr(sharded, "_new_group_admissible", lambda: True)
    p = replace(plan().problem, max_tier=7, require_gradients=False)

    def choose(problem, budget=None):
        stats = dict(modes=13, blocks=comb(20, 7), edges=13 * comb(19, 6))
        return sharded.choose_workers(ctx, problem, budget, stats)

    assert choose(p) == 4
    assert choose(replace(p, require_gradients=True)) == 2
    assert choose(replace(p, initial=p.initial.repeat(4, 1, 1))) == 8
    # The same amount of work still needs the reverse halo in training.
    wide = replace(p, initial=p.initial.repeat(4, 1, 1), require_gradients=True)
    assert choose(wide) == 4
    assert choose(p, 10**9) == 8
    assert choose(replace(p, rk_tolerance=1e-5)) == 8
    ctx.node_count = 2
    assert choose(p) == 8
    ctx.node_count = 1
    monkeypatch.setattr(sharded, "_new_group_admissible", lambda: False)
    assert choose(p) == 8


@pytest.mark.parametrize(
    "ranks,blocks,graph,expected",
    [
        (2, 110056, True, False),
        (2, 216860, True, True),
        (4, 110056, True, True),
        (8, 110056, True, True),
        (8, 110056, False, False),
        (8, 216860, False, True),
        (8, 300000, False, True),
    ],
)
def test_projected_distribution_crossover(ranks, blocks, graph, expected):
    from flagquantum.runtime.evolution.sharded import select_distribution

    def decide(budget=None, projected=True):
        return select_distribution(
            modes=22,
            tier=6,
            blocks=blocks,
            edges=5 * blocks,
            block_bytes=64,
            ranks=ranks,
            cuda=True,
            dense_bytes=10**8,
            budget=budget,
            graded=True,
            projected=projected,
            cuda_graph=graph,
        )

    use, reason, estimate = decide()
    assert use is expected
    assert reason == ("large_hierarchy" if expected else "small_hierarchy")
    assert estimate["cuda_graph"] == int(graph)
    assert decide(10**7)[:2] == (True, "local_storage_exceeds_budget")
    assert decide(projected=False)[0]


@pytest.mark.parametrize(
    "ranks,blocks,graph,shard",
    [
        (2, 216860, True, False),
        (4, 110056, True, False),
        (8, 110056, True, True),
        (4, 216860, True, True),
        (8, 216860, True, True),
        (4, 216860, False, False),
    ],
)
def test_compact_parity_work_threshold(ranks, blocks, graph, shard):
    from flagquantum.runtime.evolution.sharded import select_distribution

    use, _, estimate = select_distribution(
        modes=22,
        tier=6,
        blocks=blocks,
        edges=5 * blocks,
        block_bytes=64,
        ranks=ranks,
        cuda=True,
        dense_bytes=10**8,
        budget=None,
        graded=True,
        projected=True,
        paired=True,
        cuda_graph=graph,
    )
    assert use == shard
    assert estimate["parity_eligible"] == 1
