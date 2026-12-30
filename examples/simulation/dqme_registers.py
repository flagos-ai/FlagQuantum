"""View the same qubit and spin-one model in two basis orders."""

import torch

import flagquantum as fq


def main() -> None:
    d = fq.dynamics
    spin = fq.Register(1, name="spin")
    atom = fq.Register(1, dim=3, name="atom")
    bath = d.DrudeLorentzBath(
        reorganization_energy=0.16, cutoff=0.8, temperature=0.6
    ).decompose("pade", order=2)
    h = fq.X(spin) + 0.3 * fq.Sz(atom) + 0.1 * fq.Z(spin) * fq.Sx(atom)
    for order in ([spin, atom], [atom, spin]):
        system = d.OpenQuantumSystem(
            registers=order, hamiltonian=h, coupling=fq.Sz(atom), bath=bath
        )
        print(system)
        result = fq.run(
            system,
            solver=d.DQME(max_tier=2),
            initial_state={spin: 0, atom: 2},
            times=torch.linspace(0, 0.1, 21, dtype=torch.float64),
        )
        print("Initial basis index", result.probabilities[0].argmax().item())
        print("Final Sz", result.expectation(fq.Sz(atom))[-1].item())
        print("Final atom populations", result.marginal_probabilities(atom)[-1])


if __name__ == "__main__":
    main()
