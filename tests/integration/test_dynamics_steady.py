"""Stationary solutions, full hierarchy restart and steady correlations."""

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, PlanningError

pytestmark = pytest.mark.integration
d = fq.dynamics


def spin_bath(order=2):
    spin = fq.Register(1, name="spin")
    bath = d.DrudeLorentzBath(
        reorganization_energy=0.16, cutoff=0.8, temperature=0.6
    ).decompose("pade", order=order)
    return spin, d.OpenQuantumSystem(
        registers=[spin],
        hamiltonian=fq.X(spin) + 0.3 * fq.Z(spin),
        coupling=fq.Z(spin),
        bath=bath,
    )


@pytest.mark.parametrize("method", ["direct", "gmres"])
def test_stationary_lindblad(method):
    amp = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    m = d.OpenQuantumSystem(
        hamiltonian=fq.Z(0), collapse_ops=[fq.Sp(0), amp * fq.Sm(0)]
    )
    ss = d.steadystate(
        m,
        method=method,
        outputs=fq.expectation(fq.Z(0), name="z"),
        options=fq.ExecutionOptions(require_gradients=True),
    )
    assert isinstance(ss, d.SteadyStateResult)
    assert ss.method == method and ss.uniqueness_checked == (method == "direct")
    assert ss.residual < 1e-12
    assert ss.density_matrix.shape == (2, 2)
    assert ss.expectation("z").item() == pytest.approx(0.6)
    assert ss.purity().item() == pytest.approx(0.68)
    assert torch.autograd.grad(ss.probabilities[1], amp)[0].item() == pytest.approx(
        0.64
    )
    torch.testing.assert_close(ss.probabilities, ss.marginal_probabilities(0))
    assert ss.vn_entropy().item() > 0


def test_dqme_full_hierarchy():
    spin, m = spin_bath(4)
    solver = d.DQME(max_tier=4)
    ss = d.steadystate(m, solver=solver)
    reference = d.steadystate(m, solver=solver, method="direct")
    assert ss.method == "gmres"
    assert ss.plan.auxiliary_count == 126
    assert ss.checkpoint().blocks[1:].abs().max() > 0.001
    torch.testing.assert_close(
        ss.checkpoint().blocks, reference.checkpoint().blocks, atol=1e-9, rtol=0
    )
    assert ss.residual < 1e-10
    assert ss.diagnostics()["maximum_trace_drift"] < 1e-10
    times = torch.linspace(0, 0.2, 21, dtype=torch.float64)
    evolved = ss.resume(times=times)
    torch.testing.assert_close(
        evolved.checkpoint().blocks, ss.checkpoint().blocks, atol=1e-10, rtol=0
    )
    torch.testing.assert_close(fq.run(ss.plan).density_matrices[0], ss.density_matrix)
    corr = ss.correlation(fq.Z(spin), fq.Z(spin), delays=times)
    assert corr.values[0].item() == pytest.approx(1)
    assert corr.values[-1].imag.abs() > 0.01
    late = evolved.correlation(fq.Z(spin), fq.Z(spin), delays=times)
    torch.testing.assert_close(corr.values, late.values, atol=1e-10, rtol=0)


def test_stationary_cavity_spectrum():
    cavity = fq.Register(1, dim=3)
    a = fq.boson.annihilate(cavity)
    m = d.OpenQuantumSystem(
        registers=[cavity], hamiltonian=1.2 * a.dag() * a, collapse_ops=[0.4 * a]
    )
    ss = d.steadystate(m)
    assert ss.expectation(a.dag() * a).abs() < 1e-12
    tau = torch.linspace(0, 1, 51, dtype=torch.float64)
    corr = ss.correlation(a, a.dag(), delays=tau)
    torch.testing.assert_close(
        corr.values, torch.exp((-0.08 - 1.2j) * tau), atol=1.0e-8, rtol=0
    )
    assert corr.spectrum([1.2]).values.item() == pytest.approx(
        2 * torch.trapezoid(torch.exp(-0.08 * tau), tau).item()
    )


def test_mixed_stationary_state():
    r = fq.Register(2)
    m = d.OpenQuantumSystem(
        registers=[r],
        hamiltonian=fq.X(r[0]) + fq.Z(r[1]),
        collapse_ops=[0.5 * fq.Sp(r[0]), fq.Sp(r[1])],
        coupling=fq.Z(r[0]),
        bath=d.BosonicBath([0.12], [1.0]),
    )
    ss = d.steadystate(m, solver=d.DQME(max_tier=2, store_hierarchy="none"))
    assert ss.reduced_density_matrix(r[1])[0, 0].item() == pytest.approx(1)
    assert ss.mutual_information(r[0], r[1]).abs() < 1e-10
    assert ss.checkpoint().blocks.shape == (3, 4, 4)


def test_rejections():
    _, m = spin_bath()
    with pytest.raises(TypeError, match="max_tier"):
        d.steadystate(m)
    with pytest.raises(CapabilityError, match="direct evolution"):
        d.steadystate(m, solver=d.DQME(max_tier=2, path="circuit"))
    with pytest.raises(CapabilityError, match="time-independent"):
        d.steadystate(
            d.OpenQuantumSystem(hamiltonian=d.TimeDependent(fq.X(0), torch.cos))
        )
    with pytest.raises(ValueError, match="not unique"):
        d.steadystate(d.OpenQuantumSystem(hamiltonian=fq.Z(0), collapse_ops=[fq.Z(0)]))
    with pytest.raises(RuntimeError, match="did not converge"):
        d.steadystate(m, solver=d.DQME(max_tier=2), method="gmres", max_iterations=1)
    with pytest.raises(PlanningError, match="workspace"):
        d.steadystate(
            m,
            solver=d.DQME(max_tier=2),
            method="direct",
            options=fq.ExecutionOptions(memory_limit_bytes=5000),
        )
    with pytest.raises(ValueError, match="positive semidefinite"):
        d.steadystate(
            d.OpenQuantumSystem(
                hamiltonian=fq.X(0) + 0.3 * fq.Z(0),
                coupling=fq.Z(0),
                bath=d.BosonicBath([0.16 - 0.08j], [1.0]),
            ),
            solver=d.DQME(max_tier=4),
        )


def test_bath_gradient_and_preflight():
    slopes = []
    for method in ("direct", "gmres"):
        energy = torch.tensor(0.16, dtype=torch.float64, requires_grad=True)
        bath = d.DrudeLorentzBath(
            reorganization_energy=energy, cutoff=0.8, temperature=0.6
        ).decompose("pade", order=2)
        m = d.OpenQuantumSystem(
            hamiltonian=fq.X(0) + 0.3 * fq.Z(0), coupling=fq.Z(0), bath=bath
        )
        ss = d.steadystate(m, solver=d.DQME(max_tier=3), method=method)
        slopes.append(torch.autograd.grad(ss.expectation(fq.Z(0)), energy)[0])
    assert slopes[0].abs() > 0.01
    torch.testing.assert_close(slopes[0], slopes[1], atol=1e-8, rtol=0)
    with pytest.raises(PlanningError, match="density matrix"):
        d.steadystate(
            d.OpenQuantumSystem(hamiltonian=fq.Z(24), collapse_ops=[fq.Sp(0)]),
            options=fq.ExecutionOptions(memory_limit_bytes=10000),
        )
