"""Compare direct MPS hierarchy truncations with a small dense reference."""

import torch

import flagquantum as fq


def main() -> None:
    torch.set_num_threads(1)
    d = fq.dynamics
    model = d.OpenQuantumSystem(
        hamiltonian=fq.X(0) + 0.3 * fq.Z(0),
        coupling=fq.Z(0),
        bath=d.BosonicBath(
            eta=[(0.16 - 0.02j) / 12] * 12, gamma=torch.linspace(0.5, 2.0, 12)
        ),
    )
    request = dict(initial_state="0", times=[0.0, 0.01, 0.02, 0.03])
    reference = fq.run(model, solver=d.DQME(max_tier=5), **request)
    print("Dense state bytes", reference.plan.state_bytes)
    for bond in (2, 4):
        solver = d.DQME(max_tier=5, compression="mps", max_bond=bond, cutoff=1e-12)
        result = fq.run(model, solver=solver, **request)
        error = (result.density_matrices - reference.density_matrices).abs().max()
        print("Max error", error.item(), result.compression_stats)
        torch.testing.assert_close(
            result.density_matrices, reference.density_matrices, atol=1e-9, rtol=0
        )


if __name__ == "__main__":
    main()
