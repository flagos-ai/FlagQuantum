"""Compare driven cavity loss with and without an additional memory bath."""

import torch

import flagquantum as fq


def main() -> None:
    d = fq.dynamics
    spin = fq.Register(1, name="spin")
    cavity = fq.Register(1, dim=4, name="cavity")
    a = fq.boson.annihilate(cavity)
    exchange = fq.Sp(spin) * a

    def drive(t: torch.Tensor) -> torch.Tensor:
        return 0.2 * torch.cos(1.5 * t)

    h = (
        0.5 * fq.Z(spin)
        + 1.2 * a.dag() * a
        + 0.1 * (exchange + exchange.dag())
        + d.TimeDependent(fq.X(spin), drive)
    )
    shared = dict(
        registers=[spin, cavity],
        hamiltonian=h,
        collapse_ops=[0.1 * a, 0.05 * fq.Sm(spin)],
    )
    markov = d.OpenQuantumSystem(**shared)
    mixed = d.OpenQuantumSystem(
        **shared,
        coupling=fq.Z(spin),
        bath=d.BosonicBath(eta=[0.16 - 0.08j], gamma=[1.0]),
    )
    for system, solver in [(markov, d.Lindblad()), (mixed, d.DQME(max_tier=3))]:
        result = fq.run(
            system,
            solver=solver,
            initial_state={spin: fq.states.plus(), cavity: fq.states.vacuum()},
            times=torch.linspace(0, 1, 101, dtype=torch.float64),
        )
        print(
            result.plan.to_dict()["equation"], result.expectation(fq.X(spin))[-1].item()
        )


if __name__ == "__main__":
    main()
