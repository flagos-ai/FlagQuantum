"""Stationary spin polarization, correlation and finite-window spectrum."""

import torch

import flagquantum as fq


def main() -> None:
    d = fq.dynamics
    spin = fq.Register(1, name="spin")
    bath = d.DrudeLorentzBath(
        reorganization_energy=0.16, cutoff=0.8, temperature=0.6
    ).decompose("pade", order=4)
    system = d.OpenQuantumSystem(
        registers=[spin],
        hamiltonian=fq.X(spin) + 0.3 * fq.Z(spin),
        coupling=fq.Z(spin),
        bath=bath,
    )
    ss = d.steadystate(system, solver=d.DQME(max_tier=4))
    print(ss.method, ss.expectation(fq.Z(spin)).item(), ss.diagnostics())
    delays = torch.linspace(0, 2, 201, dtype=torch.float64)
    corr = ss.correlation(fq.Z(spin), fq.Z(spin), delays=delays)
    omega, spectrum = corr.spectrum()
    print(corr.values[0], omega.shape, spectrum.shape)


if __name__ == "__main__":
    main()
