"""Spin and truncated cavity with a bosonic bath on the spin."""

import flagquantum as fq


def main() -> None:
    d = fq.dynamics
    spin = fq.Register(1, name="spin")
    cavity = fq.Register(1, dim=16, name="cavity")
    a = fq.boson.annihilate(cavity)
    exchange = fq.Sp(spin) * a
    bath = d.DrudeLorentzBath(
        reorganization_energy=0.16, cutoff=0.8, temperature=0.6
    ).decompose("pade", order=4)
    system = d.OpenQuantumSystem(
        registers=[spin, cavity],
        hamiltonian=(
            0.5 * fq.Z(spin) + 1.2 * a.dag() * a + 0.1 * (exchange + exchange.dag())
        ),
        coupling=fq.X(spin),
        bath=bath,
    )
    result = fq.run(
        system,
        solver=d.DQME(max_tier=4),
        initial_state={spin: fq.states.plus(), cavity: fq.states.coherent(alpha=1.5)},
        times=[0.0, 0.001, 0.002],
    )
    print(result.expectation(fq.boson.number(cavity)))
    print(result.vn_entropy(spin, log_base=2))
    print(result.purity(spin))
    print(result.mutual_information(spin, cavity, log_base=2))


if __name__ == "__main__":
    main()
