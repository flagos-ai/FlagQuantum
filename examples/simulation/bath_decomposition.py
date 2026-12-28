"""Compare independent exponential expansions on one Drude bath."""

import torch

import flagquantum as fq


def main() -> None:
    d = fq.dynamics
    source = d.DrudeLorentzBath(reorganization_energy=0.16, cutoff=0.8, temperature=0.6)
    baths = [
        source.decompose("matsubara", order=2),
        d.decompose(source, "pade", order=4),
        source.decompose("prony", times=torch.linspace(0, 20, 1000), n_modes=8),
        source.decompose(
            "aaa", frequencies=torch.linspace(-100, 100, 2001), tolerance=1e-8
        ),
    ]
    solver = d.DQME(max_tier=2, integrator="krylov-exponential")
    for bath in baths:
        system = d.OpenQuantumSystem(hamiltonian=fq.X(0), coupling=fq.Z(0), bath=bath)
        result = fq.run(
            system,
            solver=solver,
            initial_state="0",
            times=[0.0, 0.01, 0.02],
            outputs=fq.expectation(fq.Z(0)),
        )
        print(bath.diagnostics(), result.expectation()[-1].item())


if __name__ == "__main__":
    main()
