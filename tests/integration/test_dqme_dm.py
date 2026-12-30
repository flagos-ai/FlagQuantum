"""Native density-matrix DQME execution and gate noise."""

import pytest
import torch

import flagquantum as fq
from flagquantum.core.noise import NoiseModel, ReadoutError
from flagquantum.core.operators.channels import bit_flip_channel
from flagquantum.errors import CapabilityError, PlanningError

pytestmark = pytest.mark.integration


def prepare(method="density_matrix", noise=None, eta=0.16, initial="0", budget=None):
    model = fq.dynamics.DQME(
        hamiltonian=fq.Y(0) + 0.3 * fq.Z(0),
        coupling=fq.X(0),
        bath=fq.dynamics.BosonicBath([eta - 0.08j], [1.0]),
        max_tier=1,
    )
    return fq.plan(
        model,
        initial_state=initial,
        times=[0.0, 0.01, 0.03],
        solver="circuit",
        noise_model=noise,
        outputs=fq.expectation(fq.Z(0)),
        options=fq.ExecutionOptions(method=method, memory_limit_bytes=budget),
    )


def test_density_batch(monkeypatch):
    from flagquantum.simulation.dynamics.dqme import circuit

    rho = torch.tensor(
        [[[0.5, 0.2j], [-0.2j, 0.5]], [[0, 0], [0, 1]]], dtype=torch.complex128
    )
    ref = fq.run(prepare("statevector", initial=rho))
    monkeypatch.setattr(circuit, "project_dense", None)
    plan = prepare(initial=rho)
    assert plan.state_bytes == 2 * 16 * 16 * 16
    result = fq.run(plan)
    torch.testing.assert_close(
        result.density_matrices, ref.density_matrices, atol=1e-11, rtol=0
    )
    torch.testing.assert_close(result.success_probabilities, ref.success_probabilities)
    assert result.final_encoded_density_matrix.shape == (2, 8, 8)


def test_gradient():
    def grad(method):
        x = torch.tensor(0.16, dtype=torch.float64, requires_grad=True)
        return torch.autograd.grad(fq.run(prepare(method, eta=x)).expectation()[-1], x)[
            0
        ]

    torch.testing.assert_close(
        grad("density_matrix"), grad("statevector"), atol=1e-10, rtol=0
    )


def test_noisy():
    noise = NoiseModel().add("cx", bit_flip_channel(0.03), qubits=2)
    plan = prepare(noise=noise)
    assert plan.to_dict()["readout"] == "trace_reference"
    r = fq.run(plan)
    sigma = r.final_encoded_density_matrix
    assert sigma.trace().item() == pytest.approx(1)
    assert torch.linalg.eigvalsh(sigma).min() > -1e-10
    assert (sigma @ sigma).trace().real < 0.999
    column = sigma[:4, 0] + sigma[:4, 3]
    torch.testing.assert_close(
        r.density_matrices[-1], (column / (column[0] + column[3])).reshape(2, 2)
    )
    assert not torch.allclose(r.expectation(), fq.run(prepare()).expectation())


def test_limits():
    noise = NoiseModel().add("cx", bit_flip_channel(0.01))
    with pytest.raises(PlanningError):
        prepare(budget=4095)
    with pytest.raises(CapabilityError, match="noise_model"):
        prepare("statevector", noise)
    with pytest.raises(CapabilityError, match="readout"):
        prepare(noise=noise.add_readout(0, ReadoutError(((0.9, 0.1), (0.1, 0.9)))))
    with pytest.raises(ValueError, match="no effect"):
        fq.run(prepare(noise=NoiseModel().add("h", bit_flip_channel(0.1))))


def test_native_kraus_branch_mass():
    from flagquantum.core.ir.circuit import CircuitIR, Instruction
    from flagquantum.runtime.planner import lower_noise_model
    from flagquantum.simulation.numerics.postselection import project_density

    ir = CircuitIR(2, (Instruction("cx", (0, 1)),))
    noise = NoiseModel().add("cx", bit_flip_channel(0.25))
    initial = torch.diag(torch.tensor([1.0, 0.0], dtype=torch.complex128))[None]
    state, mass = project_density(initial, lower_noise_model(ir, noise))
    assert mass.item() == pytest.approx(0.75)
    torch.testing.assert_close(state[0], torch.diag(initial.new_tensor([0.75, 0.25])))
