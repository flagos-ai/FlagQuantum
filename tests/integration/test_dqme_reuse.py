"""Fixed-plan reuse, stale-input protection and prefix layout isolation."""

import gc
import weakref
from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.dynamics.dqme.evolution import PreparedRK4
from flagquantum.simulation.dynamics.dqme.generator import Generator
from flagquantum.simulation.dynamics.dqme.shard import evolve_local, shared_partition

pytestmark = pytest.mark.integration
d = fq.dynamics


def make_plan(strength=0.1, **options):
    model = d.OpenQuantumSystem(
        hamiltonian=fq.X(0),
        coupling=fq.Z(0),
        bath=d.BosonicBath([strength, 0.12], [1.0, 2.0]),
    )
    return fq.plan(
        model,
        solver=d.DQME(max_tier=3),
        initial_state="0",
        times=[0.0, 0.03, 0.07, 0.12],
        options=fq.ExecutionOptions(**options),
    )


def test_fixed_inference_rebuilds_on_mutation():
    plan = make_plan()
    first = fq.run(plan)
    data = plan._cache.data
    assert data is not None
    generator = data.generator
    second = fq.run(plan)
    assert plan._cache.data.generator is generator
    torch.testing.assert_close(first.density_matrices, second.density_matrices)
    assert first.density_matrices.data_ptr() != second.density_matrices.data_ptr()
    plan.problem.coefficients[2].mul_(1.7)
    updated = fq.run(plan)
    assert plan._cache.data.generator is not generator
    replay = replace(plan)
    assert replay._cache.data is None
    torch.testing.assert_close(
        updated.density_matrices, fq.run(replay).density_matrices
    )
    assert (updated.density_matrices - first.density_matrices).abs().max() > 1e-9


def test_live_inputs_and_explicit_budgets_bypass_cache():
    strength = torch.tensor(0.1, requires_grad=True)
    plan = make_plan(strength)
    with torch.no_grad():
        fq.run(plan)
    assert plan._cache.data is None
    torch.autograd.grad(fq.run(plan).density_matrices[-1, 0, 0].real, strength)
    limited = make_plan(memory_limit_bytes=1 << 20)
    fq.run(limited)
    assert limited._cache.data is None


def test_partition_is_structural_and_weak():
    p = make_plan().problem
    part = shared_partition(p, 0, 2)
    assert shared_partition(make_plan(0.2).problem, 0, 2) is part
    assert shared_partition(p, 1, 2) is not part
    assert shared_partition(replace(p, fermionic=(True,)), 0, 2) is not part
    ref = weakref.ref(part)
    del part
    gc.collect()
    assert ref() is None


def test_shard_reuses_interval_and_indices():
    p = make_plan().problem
    part = shared_partition(p, 0, 1)
    prepared = PreparedRK4()
    captures = []

    def capture(step, state, duration):
        captures.append(state.shape)
        return step, step(state, duration)

    def exchange(payload):
        return lambda: payload

    first, _ = evolve_local(p, part, exchange, prepared=prepared, capture=capture)
    indices = prepared.indices
    second, _ = evolve_local(p, part, exchange, prepared=prepared, capture=capture)
    assert len(captures) == 1 and indices is prepared.indices
    torch.testing.assert_close(first, second)


def test_project_before_halo_wait_preserves_batches():
    model = d.OpenQuantumSystem(
        hamiltonian=fq.fermion.number(0),
        coupling=fq.fermion.annihilate(0),
        bath=d.LorentzianBath(coupling=0.3, bandwidth=0.8, temperature=0.4).decompose(
            order=2
        ),
    )
    p = fq.plan(
        model, solver=d.DQME(max_tier=3), times=[0.0, 0.1], initial_state="0"
    ).problem
    part = shared_partition(p, 0, 3)
    g = Generator(
        p.hamiltonian,
        p.couplings,
        p.mode_counts,
        p.coefficients,
        p.max_tier,
        p.collapse,
        part.domain,
        fermionic=p.fermionic,
    )
    state = torch.randn(
        part.domain.total, 3, 2, 2, dtype=p.initial.dtype, requires_grad=True
    )
    ref = g(state)
    # Use the same projected matrices with the portable reduction on CPU.
    g.graded = [replace(x.fuse(part.size, p.initial), csr=None) for x in g.graded]
    out = g.local_derivative(state[: part.size], lambda: state[part.size :])
    torch.testing.assert_close(out, ref)
    grads = [torch.autograd.grad(y.abs().square().sum(), state)[0] for y in (out, ref)]
    torch.testing.assert_close(*grads)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_reuse_on_irregular_grid():
    model = d.OpenQuantumSystem(
        hamiltonian=fq.X(0),
        coupling=fq.Z(0),
        bath=d.BosonicBath([0.1, 0.12], [1.0, 2.0]),
    )
    p = fq.plan(
        model,
        solver=d.DQME(max_tier=3, cuda_graph=True),
        initial_state="0",
        times=[0.0, 0.03, 0.07, 0.12],
        options=fq.ExecutionOptions(device="cuda"),
    )
    expected = fq.run(make_plan()).density_matrices
    first = fq.run(p)
    replay = p._cache.data.replay
    assert replay is not None
    second = fq.run(p)
    assert p._cache.data.replay is replay
    torch.testing.assert_close(first.density_matrices.cpu(), expected)
    torch.testing.assert_close(second.density_matrices.cpu(), expected)


def test_first_interval_consumes_warmup_once():
    from flagquantum.simulation.dynamics.dqme.evolution import propagate

    problem = make_plan().problem
    prepared = PreparedRK4()
    replays = []

    def capture(step, x, duration):
        def replay(current, dt):
            replays.append(dt)
            return step(current, dt)

        return replay, step(x, duration)

    for start in (1, 0):
        replays.clear()
        result = propagate(problem, capture=capture, prepared=prepared)[0]
        torch.testing.assert_close(result, propagate(problem)[0])
        torch.testing.assert_close(torch.stack(replays), problem.times.diff()[start:])


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_fused_rk_interval_matches_classical_stages(dtype):
    pytest.importorskip("triton")
    from flagquantum.simulation.dynamics.dqme.parity import rk_interval
    from flagquantum.simulation.dynamics.integrators import advance_interval

    rng = torch.Generator(device="cuda").manual_seed(44)
    state = torch.randn(1083, 8, dtype=dtype, device="cuda", generator=rng)
    dt = torch.tensor(0.014, device="cuda", dtype=torch.float64)
    stages = []

    def derivative(x):
        stages.append(x.clone())
        return x * (0.5 + 1j)

    actual = rk_interval(derivative, state, dt)
    expected = advance_interval(
        derivative,
        state,
        dt,
        method="runge-kutta",
        solve_tolerance=1e-8,
        solve_max_iterations=1,
    )[0]
    assert len(stages) == 16
    torch.testing.assert_close(stages[:8], stages[8:])
    torch.testing.assert_close(actual, expected)
