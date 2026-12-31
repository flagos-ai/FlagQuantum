"""Independent damped-level covariance reference for graded DQME-SQ."""

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError

pytestmark = pytest.mark.integration
d = fq.dynamics
dot = fq.Register(1, name="dot")
n = fq.fermion.number(dot)
c = fq.fermion.annihilate(dot)
times = torch.linspace(0, 2, 9, dtype=torch.float64)
levels = [(0.5, 0.8, 0.4, 0.6), (0.7, 0.1, 0.3, -0.7)]


def bath(entries):
    return d.FermionicBath(
        eta_plus=[g * g * f for g, f, _, _ in entries],
        eta_minus=[g * g * (1 - f) for g, f, _, _ in reversed(entries)],
        gamma_plus=[k - 1j * w for _, _, k, w in entries],
        gamma_minus=[k + 1j * w for _, _, k, w in reversed(entries)],
    )


def model(*interactions):
    return d.OpenQuantumSystem(
        registers=[dot], hamiltonian=0.25 * n, interactions=interactions
    )


def solve(system, solver, initial=0, grid=times, **kwargs):
    return fq.run(
        system,
        solver=solver,
        initial_state={dot: initial} if isinstance(initial, int) else initial,
        times=grid,
        outputs=fq.expectation(n),
        **kwargs,
    )


@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize("initial", [0, 1])
def test_two_levels(separate, initial):
    # The upper right block integrates the constant noise term in
    # dC/dt = M C + C M† + D for the three physical orbitals.
    m = torch.tensor(
        [[-0.25j, -0.5j, -0.7j], [-0.5j, -0.4 - 0.6j, 0], [-0.7j, 0, -0.3 + 0.7j]],
        dtype=torch.complex128,
    )
    noise = m.new_tensor([0, 0.64, 0.06]).diag()
    augmented = torch.cat(
        [torch.cat([m, noise], 1), torch.cat([torch.zeros_like(m), -m.mH], 1)]
    )
    u, v = torch.matrix_exp(times[:, None, None] * augmented)[:, :3].chunk(2, dim=-1)
    ref = (u @ m.new_tensor([initial, 0.8, 0.1]).diag() + v) @ u.mH
    baths = [bath([entry]) for entry in levels] if separate else [bath(levels)]
    system = model(*(d.Interaction(operator=c, bath=b) for b in baths))
    result = solve(
        system,
        d.DQME(max_tier=6, integrator="krylov-exponential", solve_tolerance=1e-12),
        initial,
    )
    assert result.plan.auxiliary_count == 16
    assert result.plan.edge_count == 32
    torch.testing.assert_close(
        result.expectation(), ref[:, 0, 0].real, atol=1e-9, rtol=0
    )


def test_gradient_and_saturation():
    g = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    system = model(d.Interaction(operator=c, bath=bath([(g, 0.8, 0.4, 0.6)])))
    result = solve(
        system,
        d.DQME(tolerance=1e-8),
        options=fq.ExecutionOptions(require_gradients=True),
    )
    assert result.convergence.converged
    assert result.convergence.selected_tier == 2
    m = torch.tensor(
        [[-0.25j, 0], [0, -0.4 - 0.6j]], dtype=torch.complex128
    ) - 1j * g * torch.eye(2).flip(0)
    ref = 0.8 * (1 - torch.matrix_exp(2 * m)[0, 0].abs().square())
    torch.testing.assert_close(
        torch.autograd.grad(result.expectation()[-1], g)[0],
        torch.autograd.grad(ref, g)[0],
        atol=1e-7,
        rtol=0,
    )


def test_mixed_resume(tmp_path):
    f = d.Interaction(operator=c, bath=bath(levels[:1]))
    b = d.Interaction(operator=n, bath=d.BosonicBath([0.15 - 0.02j], [1.2]))
    solver = d.DQME(max_tier=3, store_hierarchy="final")
    full = solve(model(b, f), solver)
    assert full.plan.auxiliary_count == 12
    assert full.plan.edge_count == 18
    first = solve(model(f, b), solver, grid=times[:5])
    path = tmp_path / "mixed.pt"
    first.checkpoint().save(path)
    saved = d.HierarchyState.load(path)
    assert saved.fermionic == (True, False)
    second = solve(model(f, b), solver, saved, times[4:])
    torch.testing.assert_close(second.expectation(), full.expectation()[4:])
    assert not torch.allclose(full.expectation(), solve(model(f), solver).expectation())


def test_invalid_pair_and_unsupported_compression():
    bad = d.FermionicBath(
        eta_plus=[0.1], eta_minus=[0.2], gamma_plus=[1j + 1], gamma_minus=[1]
    )
    with pytest.raises(ValueError, match="conjugate"):
        solve(model(d.Interaction(operator=c, bath=bad)), d.DQME(max_tier=2))
    with pytest.raises(CapabilityError, match="uncompressed"):
        solve(
            model(d.Interaction(operator=c, bath=bath(levels))),
            d.DQME(max_tier=2, compression="hermitian"),
        )


@pytest.mark.parametrize("filling", [0.0, 0.35, 1.0])
def test_steady_filling_and_integer_mode(filling):
    system = d.OpenQuantumSystem(
        dimensions=(2,),
        hamiltonian=0.25 * fq.fermion.number(0),
        coupling=fq.fermion.annihilate(0),
        bath=bath([(0.5, filling, 0.4, 0.6)]),
    )
    result = d.steadystate(
        system, solver=d.DQME(max_tier=2), outputs=fq.expectation(fq.Z(0))
    )
    assert result.expectation().item() == pytest.approx(1 - 2 * filling, abs=1e-9)


def test_fermionic_sweep():
    def build(filling):
        return model(d.Interaction(operator=c, bath=bath([(0.5, filling, 0.4, 0.6)])))

    solver = d.DQME(max_tier=2)
    points = [0.2, 0.8]
    sweep = d.sweep(
        build,
        points,
        initial_state={dot: 0},
        solver=solver,
        times=times,
        outputs=fq.expectation(n),
    )
    ref = torch.stack([solve(build(x), solver).expectation() for x in points], dim=1)
    torch.testing.assert_close(sweep.expectation(), ref)


def test_independent_dots_keep_their_own_filling():
    a, b = fq.Register(1, name="a"), fq.Register(1, name="b")
    system = d.OpenQuantumSystem(
        registers=[a, b],
        hamiltonian=0.25 * (fq.fermion.number(a) + fq.fermion.number(b)),
        interactions=[
            d.Interaction(operator=fq.fermion.annihilate(x), bath=bath([level]))
            for x, level in zip((a, b), levels, strict=True)
        ],
    )
    solver = d.DQME(max_tier=4, integrator="krylov-exponential", solve_tolerance=1e-11)
    grid = times[::4]
    result = fq.run(system, initial_state={a: 0, b: 1}, times=grid, solver=solver)
    marginals = []
    for index, level in enumerate(levels):
        single = solve(
            model(d.Interaction(operator=c, bath=bath([level]))), solver, index, grid
        )
        marginals.append(single.density_matrices)
    expected = torch.stack(
        [
            torch.kron(x.contiguous(), y.contiguous())
            for x, y in zip(*marginals, strict=True)
        ]
    )
    torch.testing.assert_close(result.density_matrices, expected, rtol=0, atol=1e-9)
