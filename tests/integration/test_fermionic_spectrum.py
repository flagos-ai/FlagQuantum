"""Thermal channel conventions, accuracy selection and GPU projection."""

import math

import pytest
import torch

import flagquantum as fq

d = fq.dynamics
pytestmark = pytest.mark.integration


def lead(t=0.4):
    return d.LorentzianBath(
        coupling=0.3, bandwidth=0.8, temperature=t, chemical_potential=0.2, center=-0.1
    )


def spectrum(w):
    return 0.3 * 0.8**2 / ((w + 0.1) ** 2 + 0.8**2)


def check(b, w, tol):
    torch.testing.assert_close(b.gamma_plus, b.gamma_minus.conj())
    for sign, a, g in [(1, b.eta_plus, b.gamma_plus), (-1, b.eta_minus, b.gamma_minus)]:
        exact = spectrum(w) * torch.sigmoid(-sign * (w - 0.2) / 0.4)
        actual = (2 * a / (g + 1j * sign * w[:, None])).sum(1).real
        torch.testing.assert_close(actual, exact, atol=tol, rtol=0)


@pytest.mark.parametrize(
    "method,order,tol", [("pade", 8, 1e-12), ("matsubara", 96, 1e-8)]
)
def test_thermal_channels(method, order, tol):
    b = d.decompose(lead(), method, order=order)
    assert len(b.gamma_plus) == order + 1
    check(b, torch.linspace(-5, 5, 401, dtype=torch.float64), tol)


@pytest.mark.parametrize("method", ["prony", "aaa"])
def test_sampled(method):
    w = torch.linspace(
        -80, 80, 16001 if method == "prony" else 1601, dtype=torch.float64
    )
    source = d.SampledFermionicSpectrum(
        frequencies=w, values=spectrum(w), temperature=0.4, chemical_potential=0.2
    )
    if method == "aaa":
        b = source.decompose(method, tolerance=1e-5)
        tol = 4e-6
    else:
        b = source.decompose(
            method, n_modes=5, times=torch.linspace(0.1, 5, 50, dtype=torch.float64)
        )
        tol = 6e-4
    check(b, torch.linspace(-5, 5, 251, dtype=torch.float64), tol)


def test_series_gradient():
    def evaluate(t):
        b = lead(t).decompose("pade", order=4)
        return (b.eta_plus * torch.exp(-0.5 * b.gamma_plus)).sum().real

    t = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(evaluate, (t,))


def test_automatic_order_replays_expansion():
    def solve(bath, solver):
        m = d.OpenQuantumSystem(
            hamiltonian=0.25 * fq.fermion.number(0),
            coupling=fq.fermion.annihilate(0),
            bath=bath,
        )
        return fq.run(
            m,
            solver=solver,
            times=torch.linspace(0, 1, 4),
            initial_state="0",
            outputs=fq.expectation(fq.Z(0)),
        )

    result = solve(lead(), d.DQME(tolerance=1e-5))
    assert result.convergence.converged
    a = result.convergence.accuracy
    assert a.bath_order > 2
    assert result.plan.problem.fermion_modes == 2 * (a.bath_order + 1)
    fixed = solve(
        lead().decompose(order=a.bath_order),
        d.DQME(
            max_tier=result.convergence.selected_tier,
            integrator="krylov-exponential",
            solve_tolerance=1e-11,
        ),
    )
    torch.testing.assert_close(
        result.expectation(), fixed.expectation(), rtol=0, atol=1e-6
    )


def test_bad_lead():
    with pytest.raises(ValueError, match="positive"):
        lead(0).decompose(order=3)
    with pytest.raises(ValueError, match="coincide"):
        d.LorentzianBath(coupling=1, bandwidth=math.pi, temperature=1).decompose(
            "matsubara", order=1
        )
    with pytest.raises(ValueError, match="order"):
        lead().decompose(order=0)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graded_csr_matches_index_add():
    pytest.importorskip("triton")
    model = d.OpenQuantumSystem(
        hamiltonian=0.25 * fq.fermion.number(0),
        coupling=fq.fermion.annihilate(0),
        bath=lead().decompose(order=5),
    )
    plan = fq.plan(
        model,
        initial_state="0",
        times=[0.0, 0.01],
        solver=d.DQME(max_tier=5),
        options=fq.ExecutionOptions(device="cuda"),
    )
    assert plan.local_kernel == "triton_csr"
    p = plan.problem
    state = torch.randn(
        (plan.auxiliary_count, 2, 2), dtype=p.initial.dtype, device=p.initial.device
    )
    torch.testing.assert_close(
        p.generator(local_kernel=plan.local_kernel)(state), p.generator()(state)
    )
