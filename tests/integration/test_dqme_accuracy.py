"""Accuracy policy, fixed references and independent failure modes."""

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, PlanningError

pytestmark = pytest.mark.integration
d = fq.dynamics


def drude(lam=0.1):
    return d.DrudeLorentzBath(reorganization_energy=lam, cutoff=1.0, temperature=0.5)


def model(bath):
    return d.OpenQuantumSystem(
        hamiltonian=fq.X(0) + 0.3 * fq.Z(0), coupling=fq.Z(0), bath=bath
    )


def plan(solver, bath=None, options=None):
    return fq.plan(
        model(drude() if bath is None else bath),
        solver=solver,
        initial_state="0",
        outputs=fq.expectation(fq.Z(0)),
        times=[0, 0.05, 0.1, 0.15, 0.2],
        options=options,
    )


def test_uniform_accuracy_with_independent_reference():
    p = plan(d.DQME(tolerance=1e-6))
    assert p.to_dict()["accuracy"]["initial_order"] == 2
    assert p.to_dict()["solve_tolerance"] == pytest.approx(2.5e-8)
    result = fq.run(p)
    report = result.convergence
    a = report.accuracy
    assert a.bath_converged and a.tier_converged and a.integration_converged
    assert report.converged and report.tolerance == 1e-6
    assert a.bath_history[-2].change > a.output_tolerance >= a.bath_history[-1].change
    assert a.maximum_relative_defect <= a.solve_tolerance
    assert "Padé" in str(report)
    assert result.plan.to_dict()["modes"] == a.bath_order + 1
    assert result.plan.to_dict()["max_tier"] == report.selected_tier
    ref = fq.run(
        plan(
            d.DQME(max_tier=5, integrator="krylov-exponential", solve_tolerance=1e-10),
            drude().decompose("pade", order=8),
        )
    )
    torch.testing.assert_close(
        result.expectation(), ref.expectation(), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(fq.run(result.plan).expectation(), result.expectation())


def test_order_limit_does_not_claim_overall_success():
    with pytest.warns(RuntimeWarning, match="bath expansion did not converge"):
        r = fq.run(plan(d.DQME(tolerance=1e-6, order_limit=2)))
    assert not r.convergence.converged
    a = r.convergence.accuracy
    assert a.tier_converged and a.bath_converged is False and a.bath_order == 2
    assert "unresolved" in str(r.convergence)


def test_supplied_bath_is_not_refitted_or_certified():
    b = drude().decompose("matsubara", order=1)
    r = fq.run(plan(d.DQME(tolerance=1e-5), b))
    a = r.convergence.accuracy
    assert a.bath_converged is None and a.bath_order is None
    assert r.plan.problem.mode_counts == (2,)
    assert "unchecked" in str(r.convergence)
    with pytest.raises(ValueError, match="order_limit"):
        plan(d.DQME(tolerance=1e-6, order_limit=4), b)
    with pytest.warns(RuntimeWarning, match="tier_limit"):
        capped = fq.run(
            plan(d.DQME(tolerance=1e-10, tier_limit=3), d.BosonicBath([0.8], [1.0]))
        )
    assert (
        not capped.convergence.converged
        and not capped.convergence.accuracy.tier_converged
    )


def test_independent_baths_and_density_comparison():
    b = d.BosonicBath([0.01], [1.2])
    m = d.OpenQuantumSystem(
        hamiltonian=fq.X(0),
        interactions=[
            d.Interaction(operator=fq.X(0), bath=b),
            d.Interaction(operator=fq.Z(0), bath=drude()),
        ],
    )
    assert "determined at execution" in m.summary()
    r = fq.run(
        m, solver=d.DQME(tolerance=1e-3), initial_state="0", times=[0.0, 0.01, 0.05]
    )
    a = r.convergence.accuracy
    assert a.automatic_baths == (1,) and a.bath_converged
    assert r.convergence.metric == "Density matrix"
    assert r.plan.problem.mode_counts == (1, a.bath_order + 1)
    assert r.checkpoint().mode_counts == r.plan.problem.mode_counts


def test_drude_gradient_matches_fixed_selected_expansion():
    lam = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    opts = fq.ExecutionOptions(require_gradients=True)
    result = fq.run(plan(d.DQME(tolerance=1e-5), drude(lam), opts))
    a = result.convergence.accuracy
    fixed = fq.run(
        plan(
            d.DQME(
                max_tier=result.convergence.selected_tier,
                integrator="krylov-exponential",
                solve_tolerance=a.solve_tolerance,
            ),
            drude(lam).decompose("pade", order=a.bath_order),
            opts,
        )
    )

    def grad(r):
        return torch.autograd.grad(r.expectation()[-1], lam)[0]

    torch.testing.assert_close(grad(result), grad(fixed))


def test_growth_rechecks_memory_budget():
    budget = plan(d.DQME(max_tier=4), drude().decompose("pade", order=2)).minimum_bytes
    p = plan(
        d.DQME(tolerance=1e-6), options=fq.ExecutionOptions(memory_limit_bytes=budget)
    )
    with pytest.raises(PlanningError, match="memory_limit_bytes"):
        fq.run(p)


def test_explicit_options_and_unsupported_combinations():
    with pytest.raises(TypeError, match="max_tier"):
        d.DQME()
    with pytest.raises(ValueError, match="order_limit"):
        d.DQME(tolerance=1e-5, order_limit=1)
    with pytest.raises(CapabilityError, match="krylov"):
        plan(d.DQME(tolerance=1e-5, integrator="crank-nicolson"))
    with pytest.raises(ValueError, match="solve_tolerance"):
        plan(d.DQME(tolerance=1e-6, solve_tolerance=1e-4))
    assert (
        plan(d.DQME(tolerance=1e-6, solve_tolerance=1e-11)).problem.solve_tolerance
        == 1e-11
    )
    with pytest.raises(TypeError, match="decompose"):
        plan(d.DQME(max_tier="auto"))


def test_early_order_replays_live_checkpoint():
    lam = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    result = fq.run(
        plan(
            d.DQME(tolerance=1e-3, store_hierarchy="all"),
            drude(lam),
            fq.ExecutionOptions(require_gradients=True),
        )
    )
    assert result.convergence.accuracy.bath_order == 2
    assert result.convergence.replay_seconds is not None
    assert result.checkpoint(t=0.1).blocks.requires_grad
    assert torch.isfinite(torch.autograd.grad(result.expectation()[-1], lam)[0])


def test_replay_rechecks_retained_history_budget():
    lam = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    b = drude(lam)
    amount = plan(d.DQME(max_tier=4), b.decompose("pade", order=2)).minimum_bytes
    p = plan(
        d.DQME(tolerance=1e-3, store_hierarchy="all"),
        b,
        fq.ExecutionOptions(memory_limit_bytes=amount),
    )
    with pytest.raises(PlanningError, match="memory_limit_bytes"):
        fq.run(p)
