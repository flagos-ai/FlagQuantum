"""Verify a noisy entangled qutrit pair, its damping gradient and frozen replay."""

import torch

import flagquantum as fq
from flagquantum.core.noise import NoiseModel
from flagquantum.core.operators.channels import KrausChannel


def main() -> None:
    atoms = fq.Register(2, dim=3, name="atoms")
    a, b = atoms
    gamma = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    source = fq.Circuit(atoms).fourier(a).sum_gate(a, b)
    noisy = source.copy().amplitude_damping(a, gamma, levels=(2, 0))
    requests = [
        fq.expectation(fq.Sz(a)),
        fq.density_matrix(a),
        fq.vn_entropy(b, log_base=3),
    ]
    result = noisy.run(outputs=requests)
    result.require_value().sum().backward()
    print("Mean Sz", result.require_value().item(), "gradient", gamma.grad.item())
    print("Populations", result.density_matrix[0].diag().real.tolist())
    print("Other atom entropy in trits", result.vn_entropy.item())
    # The same relaxation expressed as two local Kraus operators.
    eye = torch.eye(3, dtype=torch.complex128)
    stay = eye + ((1 - gamma).sqrt() - 1) * eye[2].diag()
    jump = gamma.sqrt() * eye[0, :, None] * eye[2, None, :]
    explicit = source.copy().kraus(a, operators=(stay, jump))
    torch.testing.assert_close(explicit.density_matrix(), noisy.density_matrix())
    channel = KrausChannel("relaxation", (stay, jump), dimensions=(3,))
    model = NoiseModel().add("sum", channel, qubits=source.index(a))
    plan = source.plan(noise_model=model, outputs=requests)
    replay = fq.run(fq.ExecutionPlan.from_json(plan.to_json()))
    torch.testing.assert_close(replay.require_value(), result.require_value())
    print("Replay", plan.state_mode, plan.state_bytes, "state bytes")


if __name__ == "__main__":
    main()
