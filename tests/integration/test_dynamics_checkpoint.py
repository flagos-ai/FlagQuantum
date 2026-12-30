"""Memory-preserving continuation, operator ordering and finite-window spectra."""

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, PlanningError

pytestmark = pytest.mark.integration
d = fq.dynamics
grid = torch.linspace(0, 1, 41, dtype=torch.float64)


def model(eta=0.25):
    return d.OpenQuantumSystem(
        hamiltonian=fq.X(0) + d.TimeDependent(fq.Z(0), lambda t: 0.2 * t),
        coupling=fq.Z(0),
        bath=d.BosonicBath([eta], [1.2]),
        collapse_ops=[0.1 * fq.X(0)],
    )


def solve(m, times, initial="0", store=None):
    return fq.run(
        m,
        solver=d.DQME(max_tier=2, store_hierarchy=store),
        initial_state=initial,
        times=times,
        outputs=fq.expectation(fq.Z(0)),
    )


def test_split_and_disk(tmp_path):
    m = model()
    full = solve(m, grid)
    first = solve(m, grid[:21])
    second = first.resume(times=grid[20:])
    ck = first.checkpoint()
    assert ck.blocks.shape == (3, 2, 2)
    assert ck.blocks[1:].abs().max() > 1e-3
    path = tmp_path / "hierarchy.pt"
    ck.save(path)
    loaded = d.HierarchyState.load(path)
    replay = solve(m, grid[20:], loaded)
    for result in (second, replay):
        torch.testing.assert_close(
            result.density_matrices, full.density_matrices[20:], rtol=0, atol=1e-13
        )
        torch.testing.assert_close(result.expectation(), full.expectation()[20:])
        torch.testing.assert_close(result.checkpoint().blocks, full.checkpoint().blocks)
    reset = solve(m, grid[20:], ck.blocks[0])
    assert (reset.expectation() - full.expectation()[20:]).abs().max() > 1e-3


def test_memory_correlation():
    r = solve(model(), grid, store="all")
    c = r.correlation(fq.Z(0), torch.eye(2), t=0.5, delays=grid[:21])
    torch.testing.assert_close(c.values.real, r.expectation()[20:], atol=1e-13, rtol=0)
    assert c.values.imag.abs().max() < 1e-12
    torch.testing.assert_close(
        r.resume(t=0.5, times=grid[20:]).density_matrices, r.density_matrices[20:]
    )
    assert r.plan.history_bytes == 40 * r.plan.state_bytes
    with pytest.raises(PlanningError):
        fq.plan(
            model(),
            solver=d.DQME(max_tier=2, store_hierarchy="all"),
            initial_state="0",
            times=grid,
            options=fq.ExecutionOptions(memory_limit_bytes=r.plan.minimum_bytes - 1),
        )


def test_order_and_complex_values():
    r = solve(model(), grid[:2])
    for side, sign in [("left", 1), ("right", -1)]:
        c = r.correlation(fq.X(0), fq.Y(0), t=0, side=side, delays=[0])
        assert c.values.item() == pytest.approx(sign * 1j)


def test_batched_continuation_and_gradients(tmp_path):
    eta = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    m = model(eta)
    rho = torch.diag_embed(torch.eye(2, dtype=torch.complex128))
    r = solve(m, grid[:21], rho)
    c = r.correlation(fq.Z(0), torch.eye(2), delays=grid[1:21])
    assert c.values.shape == (20, 2)
    ref = solve(m, grid, rho)
    torch.testing.assert_close(c.values.real, ref.expectation()[21:])
    slope = torch.autograd.grad(c.values[-1, 0].real, eta)[0]
    torch.testing.assert_close(
        slope, torch.autograd.grad(ref.expectation()[-1, 0], eta)[0]
    )
    assert slope.abs() > 1e-4
    path = tmp_path / "snapshot.pt"
    r.checkpoint().save(path)
    assert not d.HierarchyState.load(path).blocks.requires_grad


def test_lindblad_cavity():
    r = fq.Register(1, dim=3)
    a = fq.boson.annihilate(r)
    m = d.OpenQuantumSystem(
        registers=[r], hamiltonian=1.2 * a.dag() * a, collapse_ops=[0.4 * a]
    )
    result = fq.run(m, solver=d.Lindblad(), initial_state={r: 1}, times=grid[:3])
    c = result.correlation(a.dag(), a, t=0, delays=grid)
    torch.testing.assert_close(
        c.values, torch.exp((1.2j - 0.08) * grid), atol=1e-8, rtol=0
    )
    spec = c.spectrum()
    torch.testing.assert_close(c.spectrum(spec.frequencies).values, spec.values)
    nonuniform = result.correlation(a.dag(), a, t=0, delays=[0, 0.01, 0.03])
    with pytest.raises(ValueError, match="nonuniform"):
        nonuniform.spectrum()
    assert nonuniform.spectrum([0.0]).values.item() == pytest.approx(
        2 * torch.trapezoid(nonuniform.values.real, nonuniform.delays).item()
    )


def test_checkpoint_guards():
    r = solve(model(), grid)
    with pytest.raises(ValueError, match="retained"):
        r.checkpoint(0.5)
    with pytest.raises(ValueError, match="output time"):
        r.checkpoint(5.0)
    with pytest.raises(ValueError, match="matching"):
        solve(model(0.3), [1.0, 1.1], r.checkpoint())
    with pytest.raises(ValueError, match="checkpoint time"):
        r.resume(times=[0, 0.1])
    with pytest.raises(ValueError, match="nonnegative"):
        r.correlation(fq.Z(0), fq.X(0), delays=[-0.1, 0])
    with pytest.raises(ValueError, match="retained"):
        solve(model(), grid[:2], store="none").checkpoint()
    with pytest.raises(ValueError, match="direct"):
        d.DQME(max_tier=1, path="circuit", store_hierarchy="all")
    m = d.OpenQuantumSystem(
        hamiltonian=fq.X(0), coupling=fq.Z(0), bath=d.BosonicBath([0.1], [1.0])
    )
    with pytest.raises(CapabilityError, match="direct"):
        fq.plan(
            m,
            solver=d.DQME(max_tier=1, path="circuit"),
            initial_state=r.checkpoint(),
            times=[1, 2],
        )


def test_single_precision_and_layout(tmp_path):
    r = fq.Register(1, name="spin")

    def system(site):
        return d.OpenQuantumSystem(
            registers=[site],
            hamiltonian=fq.X(site),
            coupling=fq.Z(site),
            bath=d.BosonicBath([0.2], [1.0]),
        )

    solver = d.DQME(max_tier=2)
    result = fq.run(
        system(r),
        solver=solver,
        initial_state={r: 0},
        times=[0, 0.1],
        options=fq.ExecutionOptions(precision="complex64"),
    )
    ck = result.checkpoint()
    resumed = fq.run(system(r), solver=solver, initial_state=ck, times=[0.1, 0.2])
    assert resumed.density_matrices.dtype == torch.complex64
    with pytest.raises(ValueError, match="matching"):
        fq.run(
            system(fq.Register(1, name="other")),
            solver=solver,
            initial_state=ck,
            times=[0.1, 0.2],
        )
    path = tmp_path / "bad.pt"
    torch.save({"version": 1}, path)
    with pytest.raises(ValueError, match="invalid"):
        d.HierarchyState.load(path)
