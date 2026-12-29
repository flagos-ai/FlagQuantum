"""Finite-tier bosonic workflow and independent analytic limits."""

import math

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError
from flagquantum.runtime.evolution import dqme

pytestmark = pytest.mark.unit
D = torch.float64
C = torch.complex128


def test_coherence_and_gradient_converge():
    eta = torch.tensor(0.25, dtype=D, requires_grad=True)
    times = torch.linspace(0, 2, 101, dtype=D)
    factor = -4 * (times + torch.expm1(-times))
    expected = (eta.detach() * factor).exp()
    errors = []
    for tier in (2, 4, 8):
        plan = dqme.plan(
            torch.zeros(2, 2),
            [2**-0.5] * 2,
            times,
            coupling=fq.Z(0),
            bath=dqme.BosonicBath([eta], [1.0]),
            max_tier=tier,
            outputs=fq.expectation(fq.X(0)),
            options=fq.ExecutionOptions(require_gradients=True),
        )
        result = dqme.run(plan)
        values = result.expectation()
        (gradient,) = torch.autograd.grad(values[-1], eta)
        errors.append((values.detach() - expected).abs().max().item())
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 1e-8
    assert abs(gradient - factor[-1] * expected[-1]) < 2e-7
    assert result.diagnostics()["maximum_trace_drift"] < 1e-12


@pytest.mark.parametrize(
    "method", ["runge-kutta", "krylov-exponential", "crank-nicolson"]
)
def test_conjugate_poles_and_batch(method):
    # Asymmetric oscillatory correlation. Q=diag(1,0) probes the response phase.
    rates = torch.tensor([1 + 2j, 1 - 2j], dtype=C)
    eta = torch.tensor([0.3, 0.08], dtype=C)
    rho = torch.stack([torch.ones(2, 2, dtype=C) / 2, torch.eye(2, dtype=C) / 2])
    times = torch.linspace(0, 0.3, 31, dtype=D)
    plan = dqme.plan(
        torch.zeros(2, 2),
        rho,
        times,
        coupling=torch.diag(torch.tensor([1.0, 0.0])),
        bath=dqme.BosonicBath(eta, rates),
        max_tier=4,
        method=method,
        options=fq.ExecutionOptions(batch_size=2),
    )
    assert plan.auxiliary_count == 15 and plan.state_bytes == 15 * 2 * 4 * 16
    assert plan.to_dict()["distributed"] is False
    result = dqme.run(plan)
    z = rates * times[:, None]
    exact = 0.5 * torch.exp(-((torch.expm1(-z) + z) * eta / rates**2).sum(1))
    tol = 1e-6 if method == "crank-nicolson" else 1e-9
    torch.testing.assert_close(
        result.density_matrices[:, 0, 0, 1], exact, atol=tol, rtol=0
    )
    torch.testing.assert_close(
        result.density_matrices[:, 1], rho[1].expand(len(times), 2, 2)
    )
    assert result.diagnostics()["maximum_hermiticity_error"] < 1e-10


def test_drude_and_hamiltonian_gradients():
    def objective(x):
        h = x[0] * torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=D)
        p = dqme.plan(
            h,
            "0",
            [0.0, 0.04, 0.08, 0.12],
            coupling=fq.Z(0),
            bath=fq.dynamics.DrudeLorentzBath(
                reorganization_energy=x[1], cutoff=x[2], temperature=x[3]
            ).decompose("matsubara", order=1),
            max_tier=2,
            outputs=fq.expectation(fq.Y(0), name="y"),
        )
        return dqme.run(p).expectation("y")[-1]

    x = torch.tensor([0.9, 0.1, 0.7, 0.6], dtype=D, requires_grad=True)
    assert torch.autograd.gradcheck(objective, (x,), atol=1e-8, rtol=1e-5)


def test_qutrit_float32():
    p = dqme.plan(
        torch.eye(3),
        [0, 1, 0],
        [0.0, 0.1],
        dimensions=(3,),
        coupling=torch.diag(torch.arange(3)),
        bath=dqme.BosonicBath([0.1 - 0.02j], [1.0]),
        max_tier=2,
        options=fq.ExecutionOptions(precision="complex64"),
    )
    r = dqme.run(p)
    assert r.density_matrices.dtype == torch.complex64
    torch.testing.assert_close(r.probabilities[-1], torch.tensor([0.0, 1.0, 0.0]))


@pytest.mark.parametrize("poles", [[1j + 1], [-1], [math.nan], [1.0, 1.0], []])
def test_bad_bath(poles):
    with pytest.raises(ValueError):
        dqme.plan(
            fq.X(0),
            "0",
            [0.0, 0.1],
            coupling=fq.Z(0),
            bath=dqme.BosonicBath([1.0] * len(poles), poles),
            max_tier=2,
        )


def test_refusals():
    with pytest.raises(ValueError, match="coincide"):
        fq.dynamics.DrudeLorentzBath(
            reorganization_energy=0.1, cutoff=2 * math.pi, temperature=1.0
        ).decompose("matsubara", order=1)
    with pytest.raises(CapabilityError):
        dqme.plan(
            fq.X(0),
            "0",
            [0.0, 0.1],
            coupling=fq.Z(0),
            bath=dqme.BosonicBath([0.1], [1.0]),
            max_tier=2,
            options=fq.ExecutionOptions(allow_approximate=False),
        )


def test_resource_preflight_before_enumeration():
    from flagquantum.errors import PlanningError

    bath = dqme.BosonicBath([0.01] * 10, list(range(1, 11)))

    def prepare(tier, budget):
        return dqme.plan(
            fq.X(0),
            "0",
            [0.0, 0.1],
            coupling=fq.Z(0),
            bath=bath,
            max_tier=tier,
            options=fq.ExecutionOptions(memory_limit_bytes=budget),
        )

    p = prepare(3, 10**6)
    assert p.auxiliary_count == 286
    assert p.edge_count == 660
    assert p.minimum_bytes == 286 * 80 + 660 * 64
    with pytest.raises(PlanningError, match="memory_limit_bytes"):
        prepare(30, 10**6)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_two_qubits_against_dense(device):
    x = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=D)
    z = torch.diag(torch.tensor([1.0, -1.0], dtype=D))
    identity = torch.eye(2, dtype=D)

    def solve(h, q):
        return dqme.run(
            dqme.plan(
                h,
                "00",
                [0.0, 0.01, 0.02],
                coupling=q,
                bath=dqme.BosonicBath([0.18 - 0.2j], [1.0]),
                max_tier=3,
                options=fq.ExecutionOptions(device=device),
            )
        )

    a = solve(fq.X(0) + fq.X(1), fq.Z(0) + fq.Z(1))
    b = solve(
        torch.kron(x, identity) + torch.kron(identity, x),
        torch.kron(z, identity) + torch.kron(identity, z),
    )
    assert a.density_matrices.device.type == device
    torch.testing.assert_close(a.density_matrices, b.density_matrices)


def test_no_spurious_dissipation_at_zero_residue():
    p = dqme.plan(
        fq.X(0),
        "0",
        [0.0, 0.1, 0.2],
        coupling=fq.Y(0),
        bath=dqme.BosonicBath([0.0], [1.0]),
        max_tier=1,
        method="krylov-exponential",
    )
    result = dqme.run(p)
    torch.testing.assert_close(
        result.probabilities[:, 0], p.problem.times.cos().square()
    )


def test_missing_gradient_graph_is_refused():
    p = dqme.plan(
        fq.X(0),
        "0",
        [0.0, 0.1],
        coupling=fq.Z(0),
        bath=dqme.BosonicBath([0.1], [1.0]),
        max_tier=1,
        options=fq.ExecutionOptions(require_gradients=True),
    )
    with pytest.raises(ValueError, match="gradient graph"):
        dqme.run(p)


def test_public_runtime_contract():
    import flagquantum.runtime.evolution as evolution

    assert "dqme" in evolution.__all__
    assert evolution.dqme is dqme
    assert set(dqme.__all__) == {
        "BosonicBath",
        "plan",
        "run",
        "DQMEPlan",
        "DQMEResult",
    }
    assert "dqme" not in fq.experimental.simulation.__all__
    p = dqme.plan(
        fq.X(0),
        "0",
        [0.0, 0.01],
        coupling=fq.Z(0),
        bath=dqme.BosonicBath([0.1], [1.0]),
        max_tier=2,
    )
    assert isinstance(p, dqme.DQMEPlan)
    assert isinstance(dqme.run(p), dqme.DQMEResult)


def test_unified_dynamics_contract():
    import json
    from pathlib import Path

    contract = json.loads(
        (Path(__file__).parents[2] / "contracts/dynamics-dqme-v1.json").read_text()
    )
    assert list(fq.dynamics.__all__) == contract["exports"]
    assert fq.dynamics.BosonicBath is dqme.BosonicBath
    eta = torch.tensor(0.16, dtype=D, requires_grad=True)
    bath = fq.dynamics.DrudeLorentzBath(
        reorganization_energy=eta, cutoff=0.8, temperature=0.6
    ).decompose("matsubara", order=2)
    model = fq.dynamics.DQME(
        hamiltonian=fq.X(0) + 0.3 * fq.Z(0), coupling=fq.Z(0), bath=bath, max_tier=5
    )
    grid = torch.linspace(0, 1, 101, dtype=D)
    p = fq.plan(
        model,
        initial_state="0",
        times=grid,
        outputs=fq.expectation(fq.Z(0), name="z"),
        options=fq.ExecutionOptions(require_gradients=True),
    )
    assert isinstance(p, fq.dynamics.DQMEPlan)
    r = fq.run(p)
    assert isinstance(r, fq.dynamics.DQMEResult) and r.plan is p
    z = r.expectation("z")[-1]
    assert z.item() == pytest.approx(-0.295048055301, abs=1e-9)
    assert torch.autograd.grad(z, eta)[0].item() == pytest.approx(0.4501, abs=1e-4)
    with torch.no_grad():
        other = fq.plan(
            model,
            initial_state="1",
            times=[0.0, 0.01],
            method="krylov-exponential",
            solve_tolerance=1e-9,
        )
        assert fq.run(other).probabilities[0, 1].item() == 1
        assert other.to_dict()["method"] == "krylov-exponential"


def test_unified_plan_refuses_cross_domain_inputs():
    model = fq.dynamics.DQME(
        hamiltonian=fq.X(0),
        coupling=fq.Z(0),
        bath=fq.dynamics.BosonicBath([0.1], [1.0]),
        max_tier=2,
    )
    with pytest.raises(TypeError, match="initial_state and times"):
        fq.plan(model, initial_state="0")
    with pytest.raises(CapabilityError, match="noise_model"):
        fq.plan(model, initial_state="0", times=[0.0, 0.01], noise_model=object())
    with pytest.raises(TypeError, match="require DQME"):
        fq.plan(fq.Circuit(1), times=[0.0, 0.1])
    p = fq.plan(model, initial_state="0", times=[0.0, 0.01])
    for key in (
        "initial_state",
        "shots",
        "outputs",
        "inputs",
        "options",
        "target",
        "noise_model",
        "compiler",
        "name",
        "target_qubits",
    ):
        with pytest.raises(TypeError, match="DQMEPlan"):
            fq.run(p, **{key: object()})


@pytest.mark.parametrize(
    "representation", ["statevector", "mps", "tensor_network", "auto", "density_matrix"]
)
def test_representation_and_integrator_are_independent(representation):
    model = fq.dynamics.DQME(
        hamiltonian=fq.X(0),
        coupling=fq.Z(0),
        bath=fq.dynamics.BosonicBath([0.1], [1.0]),
        max_tier=2,
    )

    def prepare():
        return fq.plan(
            model,
            initial_state="0",
            times=[0.0, 0.01],
            method="krylov-exponential",
            options=fq.ExecutionOptions(method=representation),
        )

    if representation in ("auto", "density_matrix"):
        metadata = prepare().to_dict()
        assert metadata["representation"] == "density_matrix_hierarchy"
        assert metadata["integrator"] == "krylov-exponential"
    else:
        with pytest.raises(CapabilityError, match=representation):
            prepare()


def test_search_workspace_invalidates_changed_ownership_and_depth():
    from flagquantum.simulation.dynamics.dqme.generator import (
        SearchWorkspace,
        _dense_links,
    )

    workspace = SearchWorkspace(device_cache=False)
    for counts, tier in [((1, 2), 2), ((1, 2), 5), ((2, 1), 5), ((2, 1), 1)]:

        def links(cache, counts=counts, tier=tier):
            return list(_dense_links(counts, tier, torch.device("cpu"), cache))

        actual = links(workspace)
        torch.testing.assert_close(actual, links(None))
        assert all(a is b for a, b in zip(actual, links(workspace), strict=True))
    workspace.select((2, 1), 1, 0, 2)
    assert workspace.dense is None


def test_csr_replay_reweights_without_resorting(monkeypatch):
    from flagquantum.simulation.dynamics.dqme import generator

    monkeypatch.setattr(generator, "can_fuse", lambda *args: True)
    workspace = generator.SearchWorkspace(device_cache=True)
    domain = generator.Domain(3, 3, [torch.tensor([[0, 1, 0, 1], [1, 2, 0, 2]])])
    workspace.domain = domain
    h = torch.eye(2, dtype=C)

    def build(eta, cache):
        gen = generator.Generator(
            h, (h,), (1,), (eta, eta.conj(), torch.ones_like(eta)), 2, domain=domain
        )
        gen.prepare_local(h, workspace=cache)
        return gen.fused[0]

    with torch.no_grad():
        first = build(torch.ones(1, dtype=C), workspace)
    assert workspace.csr
    eta = torch.tensor([0.1 + 0.2j], dtype=C, requires_grad=True)
    replay = build(eta, workspace)
    assert not workspace.csr
    assert replay[0] is first[0] and replay[1] is first[1]
    assert not torch.equal(first[2], replay[2])
    torch.testing.assert_close(replay, build(eta, None))
    assert torch.autograd.grad(replay[2].abs().sum(), eta)[0].abs().item() > 0


@pytest.mark.parametrize("dim,remote", [(2, 1), (3, 0), (4, 2)])
def test_shard_projection_preserves_batch_order_and_gradients(dim, remote, monkeypatch):
    from flagquantum.simulation.dynamics.dqme import generator

    monkeypatch.setattr(generator, "can_fuse", lambda *args: True)
    rng = torch.Generator().manual_seed(42)

    def sample(*shape):
        return torch.randn(*shape, dtype=C, generator=rng, requires_grad=True)

    h, q = sample(dim, dim), sample(dim, dim)
    owned = sample(3, 2, dim, dim)
    halo = sample(remote, 2, dim, dim)
    edges = torch.tensor([[0, 1, 0, 1], [1, 2, 0, 2]])
    domain = generator.Domain(3, 3 + remote, [edges])
    gamma = sample(1)
    eta = torch.ones_like(gamma)
    gen = generator.Generator(h, (q,), (1,), (eta, eta, gamma), 2, domain=domain)
    gen.prepare_local(owned[0])
    basis = torch.eye(dim**2, dtype=C).view(-1, dim, dim)
    gen.physical_matrix = gen._free(basis).flatten(1)
    gen.prepare_overlap(owned[0])
    projected = gen._project_shard(owned, lambda: halo)
    flat = torch.cat((owned, halo)).reshape(-1, dim, dim)
    free = gen._free(owned) - gen.decay[:3, None, None, None] * owned
    expected = (free.flatten(2), (q @ flat).flatten(1), (flat @ q).flatten(1))
    torch.testing.assert_close(projected, expected)
    seeds = tuple(torch.randn_like(x) for x in expected)
    args = (owned, halo, h, q, gamma)
    actual = torch.autograd.grad(projected, args, seeds, retain_graph=True)
    torch.testing.assert_close(actual, torch.autograd.grad(expected, args, seeds))


def test_shard_binding_preserves_fixed_operators():
    from flagquantum.runtime.evolution.shard_grad import bind_inputs

    p = dqme.plan(
        torch.eye(2),
        [1.0, 0.0],
        [0.0, 0.1],
        coupling=torch.eye(2),
        bath=dqme.BosonicBath([torch.tensor(0.1, requires_grad=True)], [1.0]),
        max_tier=2,
        options=fq.ExecutionOptions(require_gradients=True),
    ).problem
    bound = bind_inputs(p, None)
    assert bound.initial.requires_grad
    assert bound.hamiltonian is p.hamiltonian
    assert bound.couplings[0] is p.couplings[0]


def test_shard_binding_only_marks_live_bath_terms():
    from dataclasses import replace

    from flagquantum.runtime.evolution.shard_grad import bind_inputs

    h = torch.eye(2, dtype=C, requires_grad=True)
    p = dqme.plan(
        h,
        [1.0, 0.0],
        [0.0, 0.1],
        coupling=torch.eye(2),
        bath=dqme.BosonicBath([0.1], [1.0]),
        max_tier=2,
        options=fq.ExecutionOptions(require_gradients=True),
    ).problem
    eta, right, gamma = p.coefficients
    fixed = torch.eye(2, dtype=C)
    live = fixed.clone().requires_grad_()
    bound = bind_inputs(
        replace(
            p,
            coefficients=(eta, right, gamma.clone().requires_grad_()),
            collapse=(fixed, live),
        ),
        None,
    )
    assert bound.initial.requires_grad
    assert bound.coefficients[0] is eta and bound.coefficients[1] is right
    assert bound.collapse[0] is fixed
    for a, b in [
        (bound.coefficients[2], gamma),
        (bound.collapse[1], live),
        (bound.hamiltonian, h),
    ]:
        assert a.requires_grad
        torch.testing.assert_close(a, b)
