"""Native DQME circuit checks against FlagQuantum hierarchy evolution."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, PlanningError

pytestmark = pytest.mark.integration
METHODS = ("statevector", "mps", "tensor_network")


def model(eta=0.16, tier=2):
    return fq.dynamics.DQME(
        hamiltonian=fq.Y(0) + 0.3 * fq.Z(0),
        coupling=fq.X(0),
        bath=fq.dynamics.BosonicBath([eta - 0.08j], [1.0]),
        max_tier=tier,
    )


def solve(m, steps, eta=0.16):
    return fq.run(
        fq.plan(
            model(eta),
            initial_state="0",
            times=torch.linspace(0, 0.2, steps + 1, dtype=torch.float64),
            outputs=fq.expectation(fq.Z(0), name="z"),
            solver="circuit",
            options=fq.ExecutionOptions(method=m),
        )
    )


@pytest.mark.parametrize("method", METHODS)
def test_symmetric_product_converges(method):
    exact = fq.run(
        fq.plan(
            model(), initial_state="0", times=[0.0, 0.2], method="krylov-exponential"
        )
    )
    errors = []
    for steps in (2, 4, 8):
        r = solve(method, steps)
        assert r.plan.to_dict()["representation"] == method
        assert r.plan.circuit_qubits == 5
        assert r.log_success_probabilities.shape == (steps,)
        assert (r.success_probabilities > 0).all() and (
            r.success_probabilities <= 1 + 1e-12
        ).all()
        errors.append(
            (r.density_matrices[-1] - exact.density_matrices[-1]).abs().max().item()
        )
    assert 3.7 < errors[0] / errors[1] < 4.3
    assert 3.7 < errors[1] / errors[2] < 4.3
    assert errors[-1] < 5e-5


def test_mixed_batch_and_conjugate_poles(monkeypatch):
    from flagquantum.simulation.mps.state import MPSState
    from flagquantum.simulation.numerics.matrix_free.hamiltonian import PauliSum

    def refuse(*args, **kwargs):
        pytest.fail("unexpected densification")

    monkeypatch.setattr(MPSState, "to_statevector", refuse)
    monkeypatch.setattr(PauliSum, "dense", refuse)
    bath = fq.dynamics.BosonicBath([0.23, 0.04], [1 + 2j, 1 - 2j])
    source = fq.dynamics.DQME(
        hamiltonian=fq.X(0), coupling=fq.Y(0), bath=bath, max_tier=1
    )
    initial = torch.stack(
        (torch.eye(2) / 2, torch.tensor([[0.5, 0.5j], [-0.5j, 0.5]]))
    ).to(torch.complex128)
    kwargs = dict(initial_state=initial, times=[0.0, 0.01, 0.03])
    ref = fq.run(fq.plan(source, **kwargs))
    records = []
    for method in METHODS:
        p = fq.plan(
            source,
            **kwargs,
            solver="circuit",
            options=fq.ExecutionOptions(method=method, batch_size=2),
        )
        r = fq.run(p)
        assert r.success_probabilities.shape == (2, 2)
        torch.testing.assert_close(
            r.density_matrices, ref.density_matrices, atol=1e-5, rtol=0
        )
        records.append(r)
    for other in records[1:]:
        torch.testing.assert_close(
            records[0].density_matrices, other.density_matrices, atol=1e-11, rtol=0
        )
        torch.testing.assert_close(
            records[0].success_probabilities,
            other.success_probabilities,
            atol=1e-11,
            rtol=0,
        )


@pytest.mark.parametrize("method", METHODS)
def test_autograd_includes_branch_scale(method):
    x = torch.tensor(0.16, dtype=torch.float64, requires_grad=True)
    value = solve(method, 2, x).expectation("z")[-1]
    (grad,) = torch.autograd.grad(value, x)

    def objective(v):
        return solve(method, 2, v).expectation("z")[-1]

    delta = 1e-5
    numeric = (objective(0.16 + delta) - objective(0.16 - delta)) / (2 * delta)
    torch.testing.assert_close(grad, numeric, atol=1e-7, rtol=1e-6)


def test_refusals_and_defaults():
    def prepare(**extra):
        return fq.plan(
            model(), initial_state="0", times=[0.0, 0.01], solver="circuit", **extra
        )

    assert prepare().representation == "statevector"
    assert prepare().problem.method == "trotter"
    with pytest.raises(CapabilityError, match="trotter"):
        prepare(method="runge-kutta")
    with pytest.raises(CapabilityError, match="fixed initial state"):
        fq.plan(
            model(),
            initial_state=torch.tensor([1.0, 0.0], requires_grad=True),
            times=[0.0, 0.1],
            solver="circuit",
            options=fq.ExecutionOptions(method="mps"),
        )
    with pytest.raises(PlanningError):
        prepare(options=fq.ExecutionOptions(memory_limit_bytes=1))
    assert (
        prepare(options=fq.ExecutionOptions(method="density_matrix")).representation
        == "density_matrix"
    )
    with pytest.raises(TypeError):
        fq.plan(fq.Circuit(1), solver="circuit")
    with pytest.raises(ValueError, match="solver"):
        fq.plan(model(), initial_state="0", times=[0.0], solver="unknown")


def test_two_system_qubits_and_nonuniform_grid():
    source = fq.dynamics.DQME(
        hamiltonian=fq.X(0) + 0.2 * fq.Y(1),
        coupling=fq.Z(1),
        bath=fq.dynamics.BosonicBath([0.2], [1.0]),
        max_tier=1,
    )
    kwargs = dict(initial_state="01", times=[0.0, 0.005, 0.02])
    ref = fq.run(fq.plan(source, **kwargs))
    for method in METHODS:
        r = fq.run(
            fq.plan(
                source,
                **kwargs,
                solver="circuit",
                options=fq.ExecutionOptions(method=method),
            )
        )
        torch.testing.assert_close(
            r.density_matrices, ref.density_matrices, atol=3e-6, rtol=0
        )
