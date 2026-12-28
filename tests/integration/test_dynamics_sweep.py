"""Parameter axes, physical hierarchy packing and single-device execution."""

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, PlanningError

pytestmark = pytest.mark.integration
d = fq.dynamics
r = fq.Register(1, name="spin")
grid = [0.0, 0.002, 0.01, 0.02, 0.05]
initial = {r: fq.states.plus()}


def model(x):
    return d.OpenQuantumSystem(
        registers=[r],
        hamiltonian=fq.X(r) + x * fq.Z(r),
        coupling=fq.Z(r),
        bath=d.BosonicBath([x - 0.02j, 0.08], [1.0, 2.0]),
        collapse_ops=[0.1 * fq.Sm(r)],
    )


def single(x, solver, **kwargs):
    return fq.run(model(x), solver=solver, initial_state=initial, times=grid, **kwargs)


@pytest.mark.parametrize("compression", [None, "hermitian"])
def test_sweep_and_gradients(compression):
    points = torch.tensor([0.15, 0.2, 0.3], dtype=torch.float64, requires_grad=True)
    solver = d.DQME(max_tier=3, compression=compression, store_hierarchy="all")
    result = d.sweep(
        model,
        points,
        solver=solver,
        times=grid,
        initial_state=initial,
        chunk_size=2,
        outputs=fq.expectation(fq.Z(r), name="z"),
    )
    assert result.chunk_sizes == (2, 1)
    assert result.density_matrices.shape == (5, 3, 2, 2)
    assert result.probabilities.shape == (5, 3, 2)
    assert result.times.numel() == 5
    refs = [single(x, d.DQME(max_tier=3, store_hierarchy="all")) for x in points]
    torch.testing.assert_close(
        result.density_matrices,
        torch.stack([x.density_matrices for x in refs], 1),
        atol=1e-12,
        rtol=0,
    )
    z = result.expectation("z")
    torch.testing.assert_close(z, result.expectation(fq.Z(r)))
    g = torch.autograd.grad(z.sum(), points)[0]
    expected = torch.autograd.grad(
        sum(x.expectation(fq.Z(r)).sum() for x in refs), points
    )[0]
    torch.testing.assert_close(g, expected, atol=1e-12, rtol=0)
    for x, y in zip(result.results, refs, strict=True):
        torch.testing.assert_close(x.checkpoint(0.01).blocks, y.checkpoint(0.01).blocks)


def test_packed_checkpoint_and_complex_response():
    full = single(0.2, d.DQME(max_tier=3, store_hierarchy="all"))
    solver = d.DQME(max_tier=3, store_hierarchy="all", compression="hermitian")
    packed = single(0.2, solver)
    assert packed.plan.history_bytes * 2 == full.plan.history_bytes
    assert packed.plan.state_bytes * 2 == full.plan.state_bytes
    assert (
        sum(x.numel() * x.element_size() for x in packed._snapshots)
        == packed.plan.history_bytes + packed.plan.state_bytes
    )
    assert packed.plan.to_dict()["compression"] == "hermitian"
    for op in [fq.X(r), fq.Sp(r)]:
        got = packed.correlation(op, fq.Sm(r), t=0.01, delays=grid)
        ref = full.correlation(op, fq.Sm(r), t=0.01, delays=grid)
        torch.testing.assert_close(got.values, ref.values, atol=1e-12, rtol=0)
    resumed = packed.resume(t=0.01, times=grid[2:])
    torch.testing.assert_close(resumed.checkpoint().blocks, full.checkpoint().blocks)
    restored = fq.run(
        model(0.2), solver=solver, times=grid[2:], initial_state=full.checkpoint(0.01)
    )
    torch.testing.assert_close(restored.checkpoint().blocks, full.checkpoint().blocks)


@pytest.mark.parametrize("memory", [True, False])
def test_initial_batch_and_records(memory):
    def factory(record):
        return d.OpenQuantumSystem(
            hamiltonian=record["field"] * fq.Z(0),
            collapse_ops=[0.2 * fq.Sp(0)],
            **(
                dict(coupling=fq.X(0), bath=d.BosonicBath([0.1], [1.0]))
                if memory
                else {}
            ),
        )

    solver = d.DQME(max_tier=2, compression="hermitian") if memory else d.Lindblad()
    rho = torch.diag_embed(torch.eye(2, dtype=torch.complex128))
    points = [dict(field=0.1), dict(field=0.2)]
    y = d.sweep(factory, points, solver=solver, initial_state=rho, times=grid)
    assert y.density_matrices.shape == (5, 2, 2, 2, 2)
    for i, p in enumerate(points):
        expected = fq.run(factory(p), solver=solver, initial_state=rho, times=grid)
        torch.testing.assert_close(
            y.results[i].density_matrices, expected.density_matrices
        )


def test_guards():
    with pytest.raises(CapabilityError, match="CUDA"):
        single(0.1, d.DQME(max_tier=1, cuda_graph=True))
    with pytest.raises(CapabilityError, match="static"):
        single(
            0.1,
            d.DQME(
                max_tier=2, compression="hermitian", integrator="krylov-exponential"
            ),
        )
    bath = d.BosonicBath([0.1, 0.1], [1 + 1j, 1 - 1j])
    m = d.OpenQuantumSystem(hamiltonian=fq.X(0), coupling=fq.Z(0), bath=bath)
    with pytest.raises(CapabilityError, match="real bath"):
        fq.plan(
            m,
            solver=d.DQME(max_tier=2, compression="hermitian"),
            times=grid,
            initial_state="0",
        )
    with pytest.raises(ValueError, match="matching"):
        d.sweep(
            lambda x: m if x else model(0.1),
            [0, 1],
            solver=d.DQME(max_tier=2),
            initial_state="0",
            times=grid,
        )
    with pytest.raises(PlanningError, match="memory_limit_bytes"):
        d.sweep(
            model,
            [0.1, 0.2, 0.3],
            solver=d.DQME(max_tier=2),
            initial_state=initial,
            times=grid,
            options=fq.ExecutionOptions(memory_limit_bytes=1500),
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_graph_and_sweep():
    opts = fq.ExecutionOptions(device="cuda")
    solver = d.DQME(max_tier=2, compression="hermitian")
    graph = d.DQME(max_tier=2, compression="hermitian", cuda_graph=True)
    with torch.no_grad():
        ref = single(0.2, solver)
        y = single(0.2, graph, options=opts)
        scan = d.sweep(
            model,
            [0.2, 0.3],
            solver=solver,
            initial_state=initial,
            times=grid,
            options=opts,
        )
        torch.testing.assert_close(y.density_matrices.cpu(), ref.density_matrices)
        torch.testing.assert_close(
            scan.density_matrices[:, 0].cpu(), ref.density_matrices
        )
