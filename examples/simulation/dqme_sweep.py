"""A differentiable sweep with one register layout and two decay modes."""

import torch

import flagquantum as fq


def main() -> None:
    d = fq.dynamics
    spin = fq.Register(1, name="spin")

    def system(x):
        return d.OpenQuantumSystem(
            registers=[spin],
            hamiltonian=fq.X(spin) + x * fq.Z(spin),
            coupling=fq.Z(spin),
            bath=d.BosonicBath(eta=[x - 0.02j, 0.08], gamma=[1.0, 2.0]),
            collapse_ops=[0.1 * fq.Sm(spin)],
        )

    values = torch.linspace(0.12, 0.19, 8, dtype=torch.float64, requires_grad=True)
    result = d.sweep(
        system,
        values,
        solver=d.DQME(max_tier=4, compression="hermitian"),
        initial_state={spin: fq.states.plus()},
        times=torch.linspace(0, 1, 101, dtype=torch.float64),
        chunk_size=4,
        options=fq.ExecutionOptions(device="cpu"),
    )
    z = result.expectation(fq.Z(spin))
    gradient = torch.autograd.grad(z[-1].sum(), values)[0]
    print(result.chunk_sizes, z.shape, gradient)
    print(result.results[0].plan.state_bytes)


if __name__ == "__main__":
    main()
