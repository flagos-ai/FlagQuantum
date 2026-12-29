"""Adaptive DQME checks against exponential propagation and analytic drives."""

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.dynamics.integrators.adaptive import adaptive_interval

pytestmark = pytest.mark.integration
d = fq.dynamics


def solve(tol, **kw):
    model = d.OpenQuantumSystem(
        hamiltonian=fq.X(0) + 0.3 * fq.Z(0),
        coupling=fq.Z(0),
        bath=d.BosonicBath([0.12 - 0.04j], [1.2]),
    )
    return fq.run(
        model,
        solver=d.DQME(tolerance=tol, integrator="runge-kutta", store_hierarchy="all"),
        **kw,
    )


def test_irregular_batch_and_checkpoint():
    grid = torch.tensor([0.2, 0.201, 0.48, 0.9], dtype=torch.float64)
    batch = torch.stack([torch.diag(torch.tensor([1.0, 0.0])), torch.eye(2) / 2]).to(
        torch.complex128
    )
    req = dict(times=grid, initial_state=batch)
    loose = solve(1e-3, **req)
    r = solve(1e-7, **req)
    torch.testing.assert_close(r.times, grid, rtol=0, atol=0)
    assert r.density_matrices.shape == (4, 2, 2, 2)
    assert (
        r.maximum_relative_defect is None
        and r.plan.to_dict()["solve_tolerance"] is None
    )
    assert r.convergence.converged and r.convergence.accuracy.integration_converged
    stats = r.rk4
    assert stats is r.convergence.accuracy.rk4
    assert len(stats.intervals) == 3
    assert stats.intervals[0].accepted == 1
    assert stats.rejected > 0 and stats.accepted > loose.rk4.accepted
    assert stats.estimated_error <= stats.tolerance
    assert "RK4 estimated error" in str(r.convergence)
    model = d.OpenQuantumSystem(
        hamiltonian=fq.X(0) + 0.3 * fq.Z(0),
        coupling=fq.Z(0),
        bath=d.BosonicBath([0.12 - 0.04j], [1.2]),
    )
    ref = fq.run(
        model,
        solver=d.DQME(
            max_tier=r.convergence.selected_tier, integrator="krylov-exponential"
        ),
        **req,
    )
    torch.testing.assert_close(
        r.density_matrices, ref.density_matrices, atol=1e-7, rtol=0
    )
    for i, t in enumerate(grid):
        torch.testing.assert_close(
            r.checkpoint(t=float(t)).blocks[0], r.density_matrices[i]
        )
    resumed = r.resume(t=0.48, times=grid[-2:])
    torch.testing.assert_close(
        resumed.density_matrices, r.density_matrices[-2:], atol=1e-7, rtol=0
    )


def test_absolute_stage_times_and_live_gradient():
    amp = torch.tensor(0.42, dtype=torch.float64, requires_grad=True)
    model = d.OpenQuantumSystem(
        hamiltonian=d.TimeDependent(fq.X(0), lambda t: amp * t),
        coupling=torch.eye(2),
        bath=d.BosonicBath([0.1], [1.0]),
    )
    result = fq.run(
        model,
        solver=d.DQME(tolerance=1e-7),
        initial_state="0",
        times=[1.0, 1.35, 2.0],
        outputs=fq.expectation(fq.Z(0)),
        options=fq.ExecutionOptions(require_gradients=True),
    )
    expected = torch.cos(amp * (result.times.square() - 1))
    torch.testing.assert_close(result.expectation(), expected, atol=1e-7, rtol=0)
    grad = torch.autograd.grad(result.expectation()[-1], amp)[0]
    torch.testing.assert_close(grad, -3 * torch.sin(3 * amp), atol=2e-7, rtol=0)


def test_empty_interval_and_fixed_rk4_contract():
    r = solve(1e-5, times=[0.0], initial_state="0")
    assert r.rk4.accepted == r.rk4.rejected == 0
    assert r.rk4.estimated_error == 0
    model = d.OpenQuantumSystem(
        hamiltonian=fq.X(0), coupling=fq.Z(0), bath=d.BosonicBath([0.05], [1.0])
    )
    req = dict(initial_state="0", times=[0.0, 0.1])
    fixed = fq.run(model, solver=d.DQME(max_tier=3), **req)
    assert fixed.rk4 is None and "rk4_tolerance" not in fixed.plan.to_dict()
    with pytest.raises(ValueError, match="solve_tolerance"):
        fq.plan(
            model,
            solver=d.DQME(
                integrator="runge-kutta", tolerance=1e-5, solve_tolerance=1e-7
            ),
            **req,
        )


def test_nonfinite_retries_are_bounded():
    with pytest.raises(ValueError, match="refinement budget"):
        adaptive_interval(
            lambda _, x: x * float("nan"), torch.ones(2), None, torch.tensor(0.1), 1e-6
        )


def test_shared_first_stage_keeps_gradient_on_retries():
    calls = 0
    rate = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)

    def rhs(t, x):
        nonlocal calls
        calls += 1
        return rate * (1 + t) * x

    result, stats = adaptive_interval(
        rhs, torch.ones_like(rate), torch.zeros_like(rate), torch.ones_like(rate), 1e-8
    )
    assert stats.rejected > 0
    assert calls == 11 * (stats.accepted + stats.rejected)
    (grad,) = torch.autograd.grad(result, rate)
    torch.testing.assert_close(grad, 1.5 * torch.exp(1.5 * rate), atol=1e-7, rtol=0)
