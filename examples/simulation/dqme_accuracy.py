"""Check unified DQME accuracy against a tighter fixed reference on CPU."""

import torch

import flagquantum as fq


def main() -> None:
    d = fq.dynamics
    bath = d.DrudeLorentzBath(reorganization_energy=0.1, cutoff=1.0, temperature=0.5)
    spin = fq.Register(1, name="spin")

    def model(reservoir: d.DrudeLorentzBath | d.BosonicBath) -> d.OpenQuantumSystem:
        return d.OpenQuantumSystem(
            registers=[spin],
            hamiltonian=fq.X(spin) + 0.3 * fq.Z(spin),
            coupling=fq.Z(spin),
            bath=reservoir,
        )

    request = dict(
        initial_state={spin: 0},
        times=[0.0, 0.05, 0.1, 0.15, 0.2],
        outputs=fq.expectation(fq.Z(spin)),
    )
    result = fq.run(model(bath), solver=d.DQME(tolerance=1e-6), **request)
    print(result.convergence)
    assert result.convergence.converged
    reference = fq.run(
        model(bath.decompose("pade", order=9)),
        solver=d.DQME(
            max_tier=6, integrator="krylov-exponential", solve_tolerance=1e-10
        ),
        **request,
    )
    error = float((result.expectation() - reference.expectation()).abs().max())
    print(f"Maximum Z difference from Padé order 9, tier 6 = {error:.4g}")
    torch.testing.assert_close(
        result.expectation(), reference.expectation(), atol=1e-6, rtol=0
    )


if __name__ == "__main__":
    main()
