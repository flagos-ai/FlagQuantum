"""Cross-check automatic selection against explicit fixed hierarchies."""

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, PlanningError

pytestmark = pytest.mark.integration
d = fq.dynamics


def plan(tier="auto", *, options=None, initial="0", outputs=None, h=None, **kwargs):
    system = d.OpenQuantumSystem(
        hamiltonian=fq.X(0) if h is None else h,
        coupling=fq.Z(0),
        bath=d.BosonicBath([0.16 - 0.08j, 0.04], [1.0, 2.0]),
    )
    return fq.plan(
        system,
        solver=d.DQME(max_tier=tier, **kwargs),
        initial_state=initial,
        times=torch.linspace(0, 1, 11, dtype=torch.float64),
        outputs=outputs,
        options=options,
    )


def test_auto_uses_full_batch_trajectory_and_returns_fixed_checkpoint():
    initial = torch.stack([torch.eye(2) / 2, torch.diag(torch.tensor([1.0, 0.0]))]).to(
        torch.complex128
    )
    p = plan(initial=initial, tolerance=1.0)
    assert p.to_dict()["tier_search"]["initial_tier"] == 2
    assert p.to_dict()["max_tier"] == "auto"
    result = fq.run(p)
    report = result.convergence
    assert report.converged and report.selected_tier == 4
    assert [entry.blocks for entry in report.history] == [6, 15]
    assert "Density matrix" in str(report)
    assert report.history[0].change is None
    first = fq.run(plan(2, initial=initial))
    final = fq.run(plan(4, initial=initial))
    assert final.convergence is None
    delta = (first.density_matrices - final.density_matrices).abs().amax()
    assert float(delta) == report.history[-1].change
    torch.testing.assert_close(result.checkpoint().blocks, final.checkpoint().blocks)
    assert result.plan.to_dict()["max_tier"] == 4
    with pytest.raises(CapabilityError, match="factorized"):
        plan(initial=result.checkpoint())


def test_limit_and_observables():
    outputs = [fq.expectation(fq.X(0), name="x"), fq.expectation(fq.Z(0), name="z")]
    with pytest.warns(RuntimeWarning, match="tier_limit=5"):
        result = fq.run(plan(outputs=outputs, tier_limit=5, tolerance=1e-16))
    report = result.convergence
    assert not report.converged
    assert [v.tier for v in report.history] == [2, 4, 5]
    previous = fq.run(plan(4, outputs=outputs))
    assert report.history[-1].change == max(
        float((v - previous.observables[k]).abs().max())
        for k, v in result.observables.items()
    )


def test_each_tier_checks_its_own_budget():
    budget = plan(2).minimum_bytes
    p = plan(options=fq.ExecutionOptions(memory_limit_bytes=budget))
    assert p.minimum_bytes == budget
    with pytest.raises(PlanningError, match="memory_limit_bytes"):
        fq.run(p)


def test_selected_trajectory_keeps_gradients():
    scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)

    def solve(tier):
        return fq.run(
            plan(
                tier,
                h=scale * torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64),
                outputs=fq.expectation(fq.Z(0)),
                options=fq.ExecutionOptions(require_gradients=True),
            )
        )

    result = solve("auto")
    reference = solve(result.convergence.selected_tier)

    def grad(r):
        return torch.autograd.grad(r.expectation()[-1], scale)[0]

    torch.testing.assert_close(grad(result), grad(reference))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tolerance=0),
        dict(tolerance=True),
        dict(tolerance=float("nan")),
        dict(tier_limit=2),
        dict(tier_limit=4.5),
        dict(path="circuit"),
    ],
)
def test_invalid_auto_settings(kwargs):
    with pytest.raises(ValueError):
        d.DQME(max_tier="auto", **kwargs)
    with pytest.raises(ValueError, match="auto"):
        d.DQME(max_tier=3, tolerance=1e-5)


def test_sharded_start_leaves_room_for_comparison():
    policy = plan(tier_limit=5).tier_search
    assert policy.for_shards(2, 8).start == 3
    assert policy.for_shards(1, 5).start == 4
    with pytest.raises(PlanningError, match="tier_limit"):
        policy.for_shards(1, 6)


@pytest.mark.parametrize("compression", ["hermitian", "mps"])
def test_compressed_auto_matches_same_fixed_representation(compression):
    result = fq.run(plan(tolerance=1.0, compression=compression))
    assert result.convergence.selected_tier == 4
    fixed = fq.run(plan(4, compression=compression))
    torch.testing.assert_close(result.density_matrices, fixed.density_matrices)
