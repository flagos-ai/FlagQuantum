"""Compare direct tensor trains and decomposed generators to full hierarchies."""

import math
from itertools import combinations_with_replacement

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, PlanningError
from flagquantum.simulation.dynamics.dqme.generator import Generator
from flagquantum.simulation.dynamics.dqme.shard import evolve_local, partition
from flagquantum.simulation.dynamics.dqme.tensor_train import mpo_bytes

pytestmark = pytest.mark.integration
d = fq.dynamics


def system():
    return d.OpenQuantumSystem(
        hamiltonian=fq.X(0) + 0.3 * fq.Y(0),
        interactions=[
            d.Interaction(
                operator=fq.Z(0),
                bath=d.BosonicBath([0.1 + 0.02j, 0.1 - 0.02j], [1 + 0.2j, 1 - 0.2j]),
            ),
            d.Interaction(operator=fq.X(0), bath=d.BosonicBath([0.03], [2.0])),
        ],
        collapse_ops=[0.2 * fq.Sp(0)],
    )


def plan(**kwargs):
    return fq.plan(
        system(),
        solver=d.DQME(max_tier=2, **kwargs),
        initial_state="0",
        times=[0, 0.01, 0.04, 0.1],
        outputs=fq.expectation(fq.Z(0)),
    )


def test_mps_projection_and_no_dense_fallback(monkeypatch):
    ref = fq.run(plan())

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected construction of the full hierarchy")

    monkeypatch.setattr(Generator, "__init__", forbidden)
    p = plan(compression="mps", max_bond=32, cutoff=1e-14)
    assert p.to_dict()["representation"] == "mps_hierarchy"
    result = fq.run(p)
    assert result.compression_stats["mpo_bytes"] == mpo_bytes(p.problem)
    torch.testing.assert_close(
        result.density_matrices, ref.density_matrices, rtol=0, atol=1e-11
    )
    torch.testing.assert_close(result.expectation(), ref.expectation())
    with pytest.raises(CapabilityError, match="checkpoints"):
        result.checkpoint()


def test_truncation_and_estimate():
    low = fq.run(plan(compression="mps", max_bond=1))
    assert low.compression_stats["largest_bond"] == 1
    assert low.compression_stats["discarded_weight"] > 0
    assert (low.density_matrices - fq.run(plan()).density_matrices).abs().max() > 1e-6
    with pytest.raises(PlanningError, match="memory_limit_bytes"):
        fq.plan(
            system(),
            solver=d.DQME(max_tier=2, compression="mps"),
            initial_state="0",
            times=[0, 0.1],
            options=fq.ExecutionOptions(memory_limit_bytes=1000),
        )


def test_large_mode_count():
    modes = 12
    m = d.OpenQuantumSystem(
        hamiltonian=fq.X(0),
        coupling=fq.Z(0),
        bath=d.BosonicBath([0.01] * modes, list(range(1, modes + 1))),
    )
    r = fq.run(
        m,
        solver=d.DQME(max_tier=5, compression="mps", max_bond=2),
        initial_state="0",
        times=[0, 0.001],
    )
    assert r.plan.auxiliary_count == math.comb(17, 5)
    assert (
        r.compression_stats["peak_state_bytes"] + r.compression_stats["mpo_bytes"]
        < r.plan.to_dict()["dense_hierarchy_bytes"]
    )


@pytest.mark.parametrize(
    ("world", "modes", "depth"),
    [(2, 3, 2), (3, 3, 2), (4, 3, 2), (3, 1, 7), (5, 4, 1), (4, 5, 4), (7, 3, 5)],
)
def test_exchange_matches_global_generator(world, modes, depth):
    model = (
        system()
        if modes == 3
        else d.OpenQuantumSystem(
            hamiltonian=fq.Y(0),
            coupling=fq.X(0),
            bath=d.BosonicBath([0.1 - 0.03j] * modes, list(range(1, modes + 1))),
        )
    )
    p = fq.plan(
        model, solver=d.DQME(max_tier=depth), initial_state="0", times=[0, 0.01]
    ).problem
    n = p.auxiliary_count
    occupations = [
        tuple(node.count(i) for i in range(modes))
        for tier in range(depth + 1)
        for node in combinations_with_replacement(range(modes), tier)
    ]
    assert len(set(occupations)) == n
    state = torch.arange(n * 8, dtype=torch.float64).reshape(n, 2, 2, 2) * (1 + 0.2j)
    perm = torch.tensor(sorted(range(n), key=occupations.__getitem__))
    ordered = state[perm]
    ref = p.generator()(state)[perm]
    parts = [partition(p, i, world) for i in range(world)]
    assert sum(s.size for s in parts) == n
    for rank, part in enumerate(parts):
        rows = []
        for peer, other in enumerate(parts):
            assert part.incoming[peer] == other.outgoing[rank]
            start = sum(other.outgoing[:rank])
            rows.extend(
                other.start + j
                for j in other.indices[start : start + other.outgoing[rank]]
            )
        assert rows == sorted(set(rows))
        assert part.needs_vacuum == (0 in rows)
        block = torch.cat((ordered[part.start : part.stop], ordered[rows]))
        gen = Generator(
            p.hamiltonian,
            p.couplings,
            p.mode_counts,
            p.coefficients,
            p.max_tier,
            p.collapse,
            part.domain,
        )
        torch.testing.assert_close(gen(block), ref[part.start : part.stop])


def test_execution_guards():
    with pytest.raises(CapabilityError, match="distributed"):
        plan(shard_hierarchy=True)
    for kwargs in [
        dict(compression="mps", cuda_graph=True),
        dict(compression="mps", max_bond=0),
        dict(max_bond=2),
        dict(gradient_checkpointing=True),
        dict(shard_hierarchy=True, gradient_checkpointing=True, cuda_graph=True),
        dict(compression="mps", cutoff=-1),
        dict(compression="mps", shard_hierarchy=True),
        dict(shard_hierarchy=True, store_hierarchy="all"),
    ]:
        with pytest.raises(ValueError):
            plan(**kwargs)
    with pytest.raises(CapabilityError, match="forward"):
        fq.plan(
            system(),
            solver=d.DQME(max_tier=2, compression="mps"),
            initial_state="0",
            times=[0, 0.01],
            options=fq.ExecutionOptions(require_gradients=True),
        )


def test_overlapped_stages_capture_variable_intervals(monkeypatch):
    """Exercise the capture boundary on CPU without pretending to run CUDA."""
    reference = plan()
    problem = reference.problem
    expected = fq.run(reference).density_matrices
    part = partition(problem, 0, 1)
    events = []
    durations = []
    free = Generator._free

    def record(self, state):
        events.append("local")
        return free(self, state)

    def exchange(payload):
        events.append("launch")
        assert payload.numel() == 0

        def finish():
            events.append("join")
            return payload

        return finish

    def capture(step, initial, duration):
        assert len(initial) == part.size
        torch.testing.assert_close(duration, problem.times.diff()[0])

        def replay(x, dt):
            durations.append(dt)
            return step(x, dt)

        return replay, replay(initial, duration)

    monkeypatch.setattr(Generator, "_free", record)
    states, valid = evolve_local(problem, part, exchange, capture=capture)
    assert valid
    torch.testing.assert_close(torch.stack(durations), problem.times.diff())
    assert events == ["launch", "local", "join"] * (8 * len(durations))
    torch.testing.assert_close(states, expected, atol=1e-11, rtol=0)


def test_interval_checkpoint_replays_all_stages_and_retains_less():
    from dataclasses import replace

    problem = plan().problem
    part = partition(problem, 0, 1)

    def evaluate(count):
        initial = problem.initial.detach().requires_grad_()
        calls = []
        saved = []

        def exchange(payload):
            calls.append(None)
            return lambda: payload

        def pack(tensor):
            saved.append(tensor.numel() * tensor.element_size())
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            states, valid = evolve_local(
                replace(problem, initial=initial),
                part,
                exchange,
                checkpoint_intervals=count,
            )
        assert valid
        forward = len(calls)
        (gradient,) = torch.autograd.grad(states[-1, 0, 0].real, initial)
        assert len(calls) == forward + count * (forward // (len(problem.times) - 1))
        return states.detach(), gradient, sum(saved)

    expected, grad, baseline = evaluate(0)
    actual, replay_grad, retained = evaluate(len(problem.times) - 1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(replay_grad, grad)
    partial, partial_grad, middle = evaluate(1)
    torch.testing.assert_close(partial, expected)
    torch.testing.assert_close(partial_grad, grad)
    assert retained < middle < baseline


def test_checkpoint_budget_policy():
    from flagquantum.runtime.evolution.sharded import _checkpoint_count

    assert _checkpoint_count(10, 1000, 10, 100) == 0
    assert _checkpoint_count(10, 650, 10, 100) == 5
    assert _checkpoint_count(10, 100, 10, 100) == 10
    assert _checkpoint_count(0, 0, 10, 100) == 0
    assert d.DQME(max_tier=2, shard_hierarchy=True, gradient_checkpointing="auto")
    with pytest.raises(TypeError, match="gradient_checkpointing"):
        d.DQME(max_tier=2, shard_hierarchy=True, gradient_checkpointing="yes")


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dimension", [2, 4])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@torch.no_grad()
def test_fused_local_coupling_matches_index_add(dimension, dtype):
    pytest.importorskip("triton")
    if torch.version.cuda is None:
        pytest.skip("requires NVIDIA CUDA")
    from flagquantum.simulation.dynamics.dqme.generator import Domain

    # An upper halo, repeated local destinations and a lower halo.
    n = 1024
    rows = torch.arange(n)
    links = torch.stack((rows, rows.roll(1), rows % 2, rows % 3 + 1), dim=1)
    links = torch.cat(
        (torch.tensor([[0, n, 0, 2]]), links, torch.tensor([[n + 1, 1, 1, 1]]))
    )
    domain = Domain(n, n + 2, [links])
    rng = torch.Generator(device="cuda").manual_seed(7)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype, generator=rng)

    matrix = rand(dimension, dimension)
    generator = Generator(
        matrix,
        (rand(dimension, dimension),),
        (2,),
        (rand(2), rand(2), rand(2)),
        3,
        (),
        domain,
    )
    state = rand(n + 2, dimension, dimension)
    generator.prepare_local(state[0])
    assert generator.fused is not None
    actual = generator(state)
    generator.fused = None
    expected = generator(state)
    atol = 5e-5 if dtype == torch.complex64 else 1e-12
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("batch,dimension", [(1, 2), (2, 6)])
def test_fused_batched_mixed_gradient(dtype, batch, dimension):
    pytest.importorskip("triton")
    if torch.version.cuda is None:
        pytest.skip("requires NVIDIA CUDA")
    from flagquantum.simulation.dynamics.dqme.generator import Domain

    n = 1024
    rows = torch.arange(n)
    links = torch.stack((rows, rows.roll(1), rows % 2, rows % 3 + 1), dim=1)
    links = torch.cat(
        (torch.tensor([[0, n, 0, 2]]), links, torch.tensor([[n + 1, 1, 1, 1]]))
    )
    domain = Domain(n, n + 2, [links, links + torch.tensor([0, 0, 2, 0])])
    rng = torch.Generator(device="cuda").manual_seed(17)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype, generator=rng)

    state = rand(n + 2, batch, dimension, dimension).requires_grad_()
    h = rand(dimension, dimension)
    operators = tuple(rand(dimension, dimension).requires_grad_() for _ in range(2))
    modes = tuple(rand(4).requires_grad_() for _ in range(3))
    seed = rand(n, batch, dimension, dimension)

    def evaluate(fused):
        gen = Generator(h, operators, (2, 2), modes, 3, (), domain)
        gen.prepare_local(state[0])
        assert gen.fused is not None
        if not fused:
            gen.fused = None
        result = gen(state)
        gradients = torch.autograd.grad(result, (state, *operators, *modes), seed)
        return result.detach(), *gradients

    tolerance = 5e-4 if dtype == torch.complex64 else 1e-11
    torch.testing.assert_close(
        evaluate(True), evaluate(False), atol=tolerance, rtol=tolerance
    )


@pytest.mark.parametrize("counts", [(1,), (2, 1), (3, 2, 3), (1, 2, 1, 2)])
def test_direct_domain_preserves_checkpoint_indices(counts):
    from dataclasses import replace

    from flagquantum.simulation.dynamics.dqme.generator import hierarchy_links
    from flagquantum.simulation.dynamics.dqme.shard import direct_domain

    base = plan().problem
    for tier in range(8):
        p = replace(
            base,
            mode_counts=counts,
            coefficients=tuple(torch.ones(sum(counts)) for _ in range(3)),
            couplings=(base.couplings[0],) * len(counts),
            max_tier=tier,
        )
        domain = direct_domain(p)
        assert domain.owned == domain.total == p.auxiliary_count
        actual = sorted(
            (owner, *link)
            for owner, group in enumerate(domain.edges)
            for link in group.tolist()
        )
        assert actual == sorted(hierarchy_links(counts, tier))


def test_direct_domain_matches_all_rows_and_gradients():
    from dataclasses import replace

    p = replace(plan().problem, max_tier=5)
    state = torch.randn(
        p.auxiliary_count, 2, 2, 2, dtype=torch.complex128, requires_grad=True
    )
    eta = p.coefficients[0].detach().requires_grad_()
    p = replace(p, coefficients=(eta, *p.coefficients[1:]))
    expected = p.generator()(state)
    actual = p.generator(local_kernel="torch_index_add")(state)
    torch.testing.assert_close(actual, expected)

    def derivatives(y):
        grad = torch.autograd.grad(
            y.abs().square().sum(), (state, eta), create_graph=True
        )
        return grad, torch.autograd.grad(grad[0].abs().square().sum(), eta)

    torch.testing.assert_close(derivatives(actual), derivatives(expected))


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
def test_cuda_direct_csr_and_storage_fallback():
    from flagquantum.simulation.dynamics.dqme.evolution import propagate

    pytest.importorskip("triton")
    model = d.OpenQuantumSystem(
        hamiltonian=fq.X(0) + 0.3 * fq.Z(0),
        coupling=fq.Z(0),
        bath=d.BosonicBath([0.1 - 0.01j] * 8, list(range(1, 9))),
    )

    def prepare(**options):
        return fq.plan(
            model,
            solver=d.DQME(max_tier=5, store_hierarchy="all"),
            initial_state="0",
            times=[0.0, 0.01, 0.02],
            options=fq.ExecutionOptions(device="cuda", **options),
        )

    fast = prepare()
    info = fast.to_dict()
    assert info["coupling_kernel"] == "triton_csr"
    assert info["coupling_csr_bytes"] > 0
    base = fast.minimum_bytes - info["coupling_csr_bytes"]
    limited = prepare(memory_limit_bytes=base)
    assert limited.to_dict()["coupling_kernel"] == "torch_index_add"
    assert limited.minimum_bytes == base
    assert (
        prepare(require_gradients=True).to_dict()["coupling_kernel"]
        == "torch_index_add"
    )
    _, _, expected = propagate(fast.problem)
    for path in (fast, limited):
        result = fq.run(path)
        for t, ref in zip(result.times, expected, strict=True):
            torch.testing.assert_close(
                result.checkpoint(float(t)).blocks, ref, atol=1e-11, rtol=0
            )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize("width", [4, 8, 9, 16, 36])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_csr_ragged_rows_and_partial_warp(width, dtype):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics.dqme import accumulate

    rng = torch.Generator(device="cuda").manual_seed(19)

    def sample(*shape):
        return torch.randn(
            *shape, dtype=dtype, device="cuda", generator=rng, requires_grad=True
        )

    n = 16387 if width == 4 else 8195
    count = torch.arange(n, device="cuda") % 7
    count[:16] = 0
    count[-3:] = torch.tensor([0, 17, 1], device="cuda")
    offsets = torch.cat((count.new_zeros(1), count.cumsum(0)))
    rows = torch.arange(n, device="cuda").repeat_interleave(count)
    src = torch.randint(n + 2, (len(rows),), generator=rng, device="cuda")
    x, left, right, w = (
        sample(n, width),
        sample(n + 2, width),
        sample(n + 2, width),
        sample(len(rows), 2),
    )
    expected = x.index_add(0, rows, left[src] * w[:, :1] + right[src] * w[:, 1:])
    actual = accumulate(x, left, right, offsets, src, w, rows)
    tol = 5e-5 if dtype == torch.complex64 else 1e-11
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    seed = sample(n, width).detach()
    args = (x, left, right, w)
    torch.testing.assert_close(
        torch.autograd.grad(actual, args, seed),
        torch.autograd.grad(expected, args, seed),
        atol=tol,
        rtol=tol,
    )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize("active", ["out", "left", "right", "weights", "both", "all"])
def test_csr_selective_adjoint(active):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics.dqme import accumulate

    rng = torch.Generator(device="cuda").manual_seed(31)

    def sample(name, n, width):
        train = (
            name == active
            or active == "all"
            or (active == "both" and name in ("left", "right"))
        )
        return torch.randn(
            n,
            width,
            generator=rng,
            device="cuda",
            dtype=torch.complex128,
            requires_grad=train,
        )

    offsets = torch.tensor([0, 2, 2, 5], device="cuda")
    rows = torch.tensor([0, 0, 2, 2, 2], device="cuda")
    sources = torch.tensor([3, 1, 1, 1, 3], device="cuda")
    out = sample("out", 3, 4)
    left, right = sample("left", 4, 4), sample("right", 4, 4)
    weights = sample("weights", 5, 2)
    expected = out.index_add(
        0, rows, left[sources] * weights[:, :1] + right[sources] * weights[:, 1:]
    )
    actual = accumulate(out, left, right, offsets, sources, weights, rows)
    if not weights.requires_grad:
        assert all(
            v is not left and v is not right for v in actual.grad_fn.saved_tensors
        )
    args = tuple(t for t in (out, left, right, weights) if t.requires_grad)
    seed = sample("seed", 3, 4).detach()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, args, seed),
        torch.autograd.grad(expected, args, seed),
    )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_two_level_projection(width, dtype):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.numerics.dqme import project

    rng = torch.Generator(device="cuda").manual_seed(27)
    data = torch.randn(1031, 4, device="cuda", dtype=dtype, generator=rng)
    matrix = torch.randn(4, width, device="cuda", dtype=dtype, generator=rng)
    torch.testing.assert_close(project(data, matrix), data @ matrix)
    torch.testing.assert_close(project(data.conj(), matrix), data.conj() @ matrix)
    matrix.requires_grad_()
    loss = project(data, matrix).real.sum()
    grad = torch.autograd.grad(loss, matrix)[0]
    torch.testing.assert_close(grad, data.sum(0).conj()[:, None].expand_as(matrix))


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_parity_csr_projection(dtype):
    pytest.importorskip("triton")
    from flagquantum.simulation.dynamics.dqme.parity import ParityAction, ParityLayout

    dot = fq.Register(1, name="dot")
    n = fq.fermion.number(dot)
    d = fq.dynamics
    bath = d.FermionicBath(
        eta_plus=[0.03] * 6,
        eta_minus=[0.02] * 6,
        gamma_plus=list(range(1, 7)),
        gamma_minus=list(range(1, 7)),
    )
    model = d.OpenQuantumSystem(
        registers=[dot],
        hamiltonian=0.2 * n,
        coupling=fq.fermion.annihilate(dot),
        bath=bath,
    )
    p = fq.plan(
        model,
        solver=d.DQME(max_tier=5),
        initial_state={dot: 1},
        times=[0.0, 0.01],
        options=fq.ExecutionOptions(device="cuda", precision=str(dtype).split(".")[-1]),
    ).problem
    layout = ParityLayout.tiers(p)
    rng = torch.Generator(device="cuda").manual_seed(31)
    pairs = torch.randn(p.auxiliary_count, 2, device="cuda", dtype=dtype, generator=rng)
    gen = p.generator(local_kernel="triton_csr")
    assert gen.graded[0].csr is not None
    actual = ParityAction(gen, layout)(pairs)
    torch.testing.assert_close(layout.unpack(actual), gen(layout.unpack(pairs)))
