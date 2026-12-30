"""Charge relaxation of a quantum dot coupled to a single damped orbital."""

import torch

import flagquantum as fq


def main() -> None:
    d = fq.dynamics
    dot = fq.Register(1, name="dot")
    charge = fq.fermion.number(dot)
    g, filling, width, energy = 0.5, 0.8, 0.4, 0.6
    reservoir = d.FermionicBath(
        eta_plus=[g**2 * filling],
        eta_minus=[g**2 * (1 - filling)],
        gamma_plus=[width - 1j * energy],
        gamma_minus=[width + 1j * energy],
    )
    system = d.OpenQuantumSystem(
        registers=[dot],
        hamiltonian=0.25 * charge,
        coupling=fq.fermion.annihilate(dot),
        bath=reservoir,
    )
    # One pair of poles gives two binary modes. Tier two is complete.
    solver = d.DQME(max_tier=2, integrator="krylov-exponential", solve_tolerance=1e-11)
    times = torch.linspace(0, 10, 51, dtype=torch.float64)
    plan = fq.plan(
        system,
        solver=solver,
        initial_state={dot: 0},
        times=times,
        outputs=fq.expectation(charge),
    )
    occupation = fq.run(plan).expectation()
    for t, value in zip(times[::5], occupation[::5], strict=True):
        print(f"t = {t:5.2f}   <n> = {value:.8f}")


if __name__ == "__main__":
    main()
