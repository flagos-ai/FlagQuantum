"""Physical and execution contracts shared by Lindblad and direct DQME."""

import math

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError

pytestmark = pytest.mark.integration
d = fq.dynamics
bath = d.BosonicBath([0.12 - 0.05j], [1.2])


@pytest.mark.parametrize(
    "method", ["runge-kutta", "krylov-exponential", "crank-nicolson"]
)
def test_lindblad_amplitude_decay(method):
    r = fq.Register(1)
    model = d.OpenQuantumSystem(
        registers=[r], hamiltonian=fq.Z(r), collapse_ops=[0.5 * fq.Sp(r)]
    )
    plan = fq.plan(
        model,
        solver=d.Lindblad(integrator=method),
        initial_state={r: 1},
        times=torch.linspace(0, 1, 21, dtype=torch.float64),
    )
    result = fq.run(plan)
    assert isinstance(plan, d.DynamicsPlan) and isinstance(result, d.DynamicsResult)
    assert plan.to_dict()["equation"] == "lindblad"
    assert plan.edge_count == 0 and plan.auxiliary_count == 1
    torch.testing.assert_close(
        result.probabilities[:, 1], torch.exp(-0.25 * result.times), atol=1e-6, rtol=0
    )


def test_absolute_time_and_autograd():
    x = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    pulse = d.TimeDependent(fq.X(0), lambda t: x * t)
    model = d.OpenQuantumSystem(
        hamiltonian=pulse + d.TimeDependent(fq.X(0), lambda t: t**2 * 0.1)
    )
    result = fq.run(
        model,
        solver=d.Lindblad(),
        initial_state="0",
        times=[1.0, 1.01, 1.03, 1.06, 1.1],
        outputs=fq.expectation(fq.Z(0)),
    )
    t = result.times
    phase = x * (t**2 - 1) + 0.2 * (t**3 - 1) / 3
    z = result.expectation()
    torch.testing.assert_close(z, phase.cos(), rtol=0, atol=2e-10)
    torch.testing.assert_close(
        torch.autograd.grad(z[-1], x)[0], -phase[-1].sin() * (t[-1] ** 2 - 1)
    )


def test_cavity_loss_and_batch():
    r = fq.Register(1, dim=3)
    rate = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    model = d.OpenQuantumSystem(
        registers=[r],
        hamiltonian=fq.boson.number(r),
        collapse_ops=[rate.sqrt() * fq.boson.annihilate(r)],
    )
    state = torch.eye(3, dtype=torch.complex128)[1:]
    result = fq.run(
        model, solver=d.Lindblad(), initial_state=state, times=[0, 0.02, 0.04]
    )
    n = result.expectation(fq.boson.number(r))[-1]
    torch.testing.assert_close(
        n, torch.tensor([1.0, 2.0], dtype=torch.float64) * torch.exp(-0.04 * rate)
    )
    torch.testing.assert_close(torch.autograd.grad(n.sum(), rate)[0], -0.04 * n.sum())


def test_mixed_dissipation_on_every_block():
    r = fq.Register(1)

    def plan(jumps):
        system = d.OpenQuantumSystem(
            registers=[r],
            hamiltonian=fq.Z(r),
            coupling=fq.X(r),
            bath=bath,
            collapse_ops=jumps,
        )
        return fq.plan(
            system, solver=d.DQME(max_tier=3), initial_state={r: 0}, times=[0, 0.01]
        )

    mixed = plan([0.5 * fq.Sp(r)])
    plain = plan([])
    blocks = torch.arange(32, dtype=torch.float64).reshape(4, 2, 2, 2).to(
        torch.complex128
    ) * (1 + 0.3j)
    jump = blocks.new_tensor([[0, 0.5], [0, 0]])
    k = jump.mH @ jump
    expected = jump @ blocks @ jump.mH - (k @ blocks + blocks @ k) / 2
    torch.testing.assert_close(
        mixed.problem.generator()(blocks) - plain.problem.generator()(blocks), expected
    )


def test_driven_mixed_matches_constant():
    spin = fq.Register(1)
    cavity = fq.Register(1, dim=3)
    a = fq.boson.annihilate(cavity)

    def run(drive):
        system = d.OpenQuantumSystem(
            registers=[spin, cavity],
            hamiltonian=a.dag() * a
            + 0.2 * (fq.Sp(spin) * a + fq.Sm(spin) * a.dag())
            + drive,
            coupling=fq.Z(spin),
            bath=bath,
            collapse_ops=[0.1 * a, 0.05 * fq.Sm(spin)],
        )
        return fq.run(
            system,
            solver=d.DQME(max_tier=2),
            initial_state={spin: 0, cavity: 1},
            times=[0, 0.01, 0.04, 0.07],
        )

    driven = run(d.TimeDependent(fq.X(spin), lambda t: 0.4))
    torch.testing.assert_close(
        driven.density_matrices, run(0.4 * fq.X(spin)).density_matrices
    )
    assert driven.plan.to_dict()["collapse_count"] == 2
    assert driven.diagnostics()["maximum_trace_drift"] < 1e-12


@pytest.mark.parametrize("value", [math.inf, 1j, torch.ones(2)])
def test_invalid_pulse(value):
    system = d.OpenQuantumSystem(hamiltonian=d.TimeDependent(fq.Z(0), lambda t: value))
    with pytest.raises(ValueError, match="finite real"):
        fq.run(system, solver=d.Lindblad(), initial_state="0", times=[0, 0.1])


def test_no_silent_fallback():
    kwargs = dict(times=[0, 0.1], initial_state="0")
    h = fq.Z(0) + d.TimeDependent(fq.X(0), torch.cos)
    system = d.OpenQuantumSystem(
        hamiltonian=h, coupling=fq.Z(0), bath=bath, collapse_ops=[fq.X(0)]
    )
    with pytest.raises(CapabilityError, match="ignore"):
        fq.plan(system, solver=d.Lindblad(), **kwargs)
    with pytest.raises(CapabilityError, match="direct"):
        fq.plan(system, solver=d.DQME(max_tier=1, path="circuit"), **kwargs)
    with pytest.raises(CapabilityError, match="runge-kutta"):
        fq.plan(
            system, solver=d.DQME(max_tier=1, integrator="krylov-exponential"), **kwargs
        )
    with pytest.raises(ValueError, match="interaction"):
        fq.plan(d.OpenQuantumSystem(hamiltonian=h), solver=d.DQME(max_tier=1), **kwargs)


def test_lindblad_plan_limits():
    system = d.OpenQuantumSystem(hamiltonian=fq.Z(0), collapse_ops=[0.1 * fq.X(0)])
    kwargs = dict(solver=d.Lindblad(), initial_state="0", times=[0.0, 0.01])
    plan = fq.plan(system, **kwargs)
    assert plan.minimum_bytes == plan.state_bytes == 64
    with pytest.raises(CapabilityError, match="numerical integration"):
        fq.plan(system, **kwargs, options=fq.ExecutionOptions(allow_approximate=False))
    result = fq.run(plan)
    assert result.probabilities[-1, 1].item() == pytest.approx(
        (1 - math.exp(-0.0002)) / 2
    )
