"""Public direct-run and single-reservoir DQME contracts."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.core.noise import NoiseModel
from flagquantum.core.operators.channels import bit_flip_channel
from flagquantum.errors import CapabilityError, PlanningError

pytestmark = pytest.mark.integration
d = fq.dynamics


def spin():
    return d.OpenQuantumSystem(
        hamiltonian=fq.X(0), coupling=fq.Z(0), bath=d.BosonicBath([0.16 - 0.08j], [1.0])
    )


def test_single_bath_and_bound_plan():
    model = spin()
    assert len(model.interactions) == 1
    other = replace(model, hamiltonian=fq.Y(0))
    assert other.interactions == model.interactions
    args = dict(
        initial_state="0",
        times=[0.0, 0.01, 0.02],
        outputs=fq.expectation(fq.Z(0), name="spin"),
    )
    result = fq.run(
        model,
        solver=d.DQME(
            max_tier=2, integrator="krylov-exponential", solve_tolerance=1e-10
        ),
        **args,
    )
    explicit = d.OpenQuantumSystem(
        hamiltonian=fq.X(0),
        interactions=[
            d.Interaction(operator=fq.Z(0), bath=d.BosonicBath([0.16 - 0.08j], [1.0]))
        ],
    )
    ref = fq.run(
        fq.plan(
            explicit,
            solver=d.DQME(max_tier=2),
            method="krylov-exponential",
            solve_tolerance=1e-10,
            **args,
        )
    )
    assert result.plan.to_dict() == ref.plan.to_dict()
    torch.testing.assert_close(result.density_matrices, ref.density_matrices)
    torch.testing.assert_close(
        result.expectation("spin"), fq.run(result.plan).expectation()
    )
    for key in ("solver", "times"):
        with pytest.raises(TypeError, match="DQMEPlan"):
            fq.run(result.plan, **{key: object()})


def test_drude_autograd():
    energy = torch.tensor(0.16, requires_grad=True, dtype=torch.float64)
    model = d.OpenQuantumSystem(
        hamiltonian=fq.X(0),
        coupling=fq.Z(0),
        bath=d.DrudeLorentzBath(
            reorganization_energy=energy, cutoff=0.8, temperature=0.6
        ).decompose("matsubara", order=1),
    )
    r = fq.run(
        model,
        solver=d.DQME(max_tier=2, integrator="runge-kutta"),
        initial_state=torch.tensor([1.0, 0.0]),
        times=torch.linspace(0, 0.1, 11),
        outputs=fq.expectation(fq.Z(0)),
        options=fq.ExecutionOptions(require_gradients=True),
    )
    grad = torch.autograd.grad(r.expectation()[-1], energy)[0]
    assert torch.isfinite(grad) and grad.abs() > 0


def test_circuit_and_gate_noise():
    model = replace(spin(), interactions=spin().interactions * 2)
    args = dict(
        solver=d.DQME(max_tier=1, path="circuit", integrator="trotter"),
        initial_state="0",
        times=[0.0, 0.01],
        options=fq.ExecutionOptions(method="density_matrix"),
        noise_model=NoiseModel().add("cx", bit_flip_channel(0.001)),
    )
    r = fq.run(model, **args)
    assert r.plan.to_dict()["modes_per_interaction"] == [1, 1]
    assert r.plan.to_dict()["noise_model"]
    ref = fq.run(fq.plan(model, **args))
    torch.testing.assert_close(
        r.final_encoded_density_matrix, ref.final_encoded_density_matrix
    )
    torch.testing.assert_close(r.success_probabilities, ref.success_probabilities)


def test_construction_errors():
    h = fq.X(0)
    with pytest.raises(TypeError, match="together"):
        d.OpenQuantumSystem(hamiltonian=h, coupling=h)
    with pytest.raises(TypeError, match="together"):
        d.OpenQuantumSystem(hamiltonian=h, bath=d.BosonicBath([0.1], [1.0]))
    with pytest.raises(TypeError, match="either"):
        d.OpenQuantumSystem(hamiltonian=h, coupling=h, interactions=spin().interactions)


def test_planning_guards():
    model = spin()
    args = dict(initial_state="0", times=[0.0, 0.01])
    solver = d.DQME(max_tier=2, integrator="krylov-exponential", solve_tolerance=1e-10)
    for key in ("method", "solve_tolerance"):
        with pytest.raises(TypeError, match=key):
            fq.plan(model, solver=solver, **args, **{key: object()})
    with pytest.raises(TypeError, match="solver"):
        fq.run(model, **args)
    with pytest.raises(TypeError, match="times"):
        fq.run(model, solver=solver, initial_state="0")
    with pytest.raises(TypeError, match="OpenQuantumSystem"):
        fq.run(fq.Circuit(1), times=[0.0])
    with pytest.raises(CapabilityError, match="trotter"):
        fq.run(model, solver=replace(solver, path="circuit"), **args)
    with pytest.raises(PlanningError, match="memory_limit_bytes"):
        fq.run(
            model,
            solver=solver,
            **args,
            options=fq.ExecutionOptions(memory_limit_bytes=1),
        )
    for key in ("shots", "compiler", "inputs", "name", "target", "target_qubits"):
        with pytest.raises(TypeError, match=key):
            fq.run(model, solver=solver, **args, **{key: object()})
