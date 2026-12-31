"""Resolve a finite-temperature fermionic lead from its spectral density."""

import torch

import flagquantum as fq


def main() -> None:
    d = fq.dynamics
    dot = fq.Register(1, name="dot")
    charge = fq.fermion.number(dot)
    lead = d.LorentzianBath(
        coupling=0.3,
        bandwidth=0.8,
        center=-0.1,
        temperature=0.4,
        chemical_potential=0.2,
    )
    system = d.OpenQuantumSystem(
        registers=[dot],
        hamiltonian=0.25 * charge,
        coupling=fq.fermion.annihilate(dot),
        bath=lead,
    )
    result = fq.run(
        system,
        solver=d.DQME(tolerance=1e-5),
        times=torch.linspace(0, 1, 4, dtype=torch.float64),
        initial_state={dot: 0},
        outputs=fq.expectation(charge),
    )
    print(result.convergence)
    print(f"Final occupation {result.expectation()[-1].item():.8f}")


if __name__ == "__main__":
    main()
