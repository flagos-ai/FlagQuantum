"""Test native expansion independently of the time integrator."""

import inspect

import pytest
import torch

import flagquantum as fq

pytestmark = pytest.mark.integration
d = fq.dynamics
drude = d.DrudeLorentzBath(reorganization_energy=0.16, cutoff=0.8, temperature=0.6)
D = torch.float64


def test_solver_independence():
    assert "matsubara" not in inspect.signature(d.DQME).parameters
    assert not hasattr(d, "drude_lorentz")
    system = d.OpenQuantumSystem(
        hamiltonian=fq.Y(0),
        interactions=[
            d.Interaction(operator=fq.X(0), bath=drude.decompose("matsubara", order=1)),
            d.Interaction(operator=fq.Z(0), bath=d.decompose(drude, "pade", order=2)),
        ],
    )
    r = fq.run(system, solver=d.DQME(max_tier=2), initial_state="0", times=[0.0, 0.001])
    assert r.plan.to_dict()["modes_per_interaction"] == [2, 3]
    assert r.plan.auxiliary_count == 21
    assert r.diagnostics()["maximum_trace_drift"] < 1e-12


def test_pade_thermal_limit_and_first_pole():
    first = drude.decompose("pade", order=1)
    assert first.gamma[1].item() == pytest.approx(0.6 * 60**0.5)
    assert first.power_spectrum(0.0).item() == pytest.approx(4 * 0.16 * 0.6 / 0.8)
    times = torch.tensor([0.1, 0.2, 0.5, 1.0], dtype=D)
    ref = drude.decompose("matsubara", order=300).correlation(times)
    close = drude.decompose("pade", order=16)
    torch.testing.assert_close(close.correlation(times), ref, atol=1e-8, rtol=0)
    w = torch.linspace(-4, 4, 81, dtype=D)
    torch.testing.assert_close(
        close.power_spectrum(-w),
        torch.exp(-w / 0.6) * close.power_spectrum(w),
        atol=1e-11,
        rtol=0,
    )


def test_pade_gradient():
    def function(x):
        return (
            d.DrudeLorentzBath(
                reorganization_energy=x[0], cutoff=x[1], temperature=x[2]
            )
            .decompose("pade", order=3)
            .correlation([0.1, 0.5])
        )

    assert torch.autograd.gradcheck(
        function, (torch.tensor([0.16, 0.8, 0.6], dtype=D, requires_grad=True),)
    )


def test_prony_known_complex_pair():
    t = torch.linspace(0, 6, 101, dtype=D)
    signal = torch.exp(-0.7 * t) * (torch.cos(1.3 * t) - 0.3j * torch.sin(1.3 * t))
    expansion = d.SampledCorrelation(t, signal).decompose("prony", n_modes=2)
    assert expansion.n_modes == 2
    torch.testing.assert_close(expansion.correlation(t), signal, atol=1e-10, rtol=0)
    assert expansion.diagnostics()["relative_max_error"] < 1e-10


@pytest.mark.parametrize("center", [0.0, 1.3])
def test_aaa_known_lorentzian(center):
    w = torch.linspace(-10, 10, 501, dtype=D)
    power = 1.4 / ((w - center) ** 2 + 0.7**2)
    expansion = d.SampledSpectrum(w, power).decompose("aaa", tolerance=1e-9)
    t = torch.linspace(0, 3, 41, dtype=D)
    assert expansion.n_modes == (1 if not center else 2)
    torch.testing.assert_close(
        expansion.correlation(t),
        torch.exp(-(0.7 + 1j * center) * t),
        atol=1e-10,
        rtol=0,
    )
    model = d.OpenQuantumSystem(hamiltonian=fq.X(0), coupling=fq.Z(0), bath=expansion)
    r = fq.run(model, solver=d.DQME(max_tier=2), initial_state="0", times=[0.0, 0.01])
    assert r.diagnostics()["maximum_hermiticity_error"] < 1e-12


def test_drude_fits_off_grid():
    time = drude.decompose("prony", times=torch.linspace(0, 20, 1000), n_modes=8)
    freq = drude.decompose(
        "aaa", frequencies=torch.linspace(-100, 100, 2001), tolerance=1e-8
    )
    assert time.fit_interval[0] > 0
    assert time.relative_error < 1e-4 and freq.relative_error < 1e-8
    t = torch.tensor([0.13, 0.36, 0.75, 1.26], dtype=D)
    ref = drude.decompose("matsubara", order=200).correlation(t)
    for bath in (time, freq):
        torch.testing.assert_close(bath.correlation(t), ref, rtol=0, atol=3e-5)
        model = d.OpenQuantumSystem(hamiltonian=fq.X(0), coupling=fq.Z(0), bath=bath)
        r = fq.run(
            model, solver=d.DQME(max_tier=1), initial_state="0", times=[0.0, 0.001]
        )
        assert r.diagnostics()["maximum_trace_drift"] < 1e-10


def test_invalid_choices():
    with pytest.raises(TypeError, match="unexpected"):
        drude.decompose("aaa", order=2)
    with pytest.raises(ValueError, match="uniform"):
        drude.decompose("prony", times=[0.1, 0.2, 0.5], n_modes=1)
    with pytest.raises(ValueError, match="rank"):
        d.SampledCorrelation([0.0, 1.0, 2.0, 3.0], [1.0, 0.5, 0.25, 0.125]).decompose(
            "prony", n_modes=2
        )
    with pytest.raises(ValueError, match="unstable"):
        d.SampledCorrelation([0.0, 1.0, 2.0], [1.0, 2.0, 4.0]).decompose(
            "prony", n_modes=1
        )
    with pytest.raises(ValueError, match="two-sided"):
        drude.decompose("aaa", frequencies=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="tolerance"):
        drude.decompose("aaa", frequencies=torch.linspace(-10, 10, 81), max_terms=3)
    with pytest.raises(ValueError, match="detached"):
        d.SampledSpectrum(
            [-1.0, 0.0, 1.0], torch.ones(3, requires_grad=True)
        ).decompose("aaa")


def test_aaa_continues_until_poles_can_pair():
    expansion = drude.decompose(
        "aaa", frequencies=torch.linspace(-100, 100, 2001), tolerance=1e-4
    )
    assert expansion.relative_error <= 1e-4
    assert (expansion.gamma.real > 0).all()
