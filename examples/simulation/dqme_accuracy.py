"""Check unified DQME accuracy against a tighter fixed CPU reference."""

import argparse

import torch

import flagquantum as fq


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--rk4", action="store_true")
    parser.add_argument("--gradient", action="store_true")
    args = parser.parse_args()
    d = fq.dynamics
    device = "cuda" if args.cuda else "cpu"
    energy = torch.tensor(
        0.1, dtype=torch.float64, device=device, requires_grad=args.gradient
    )
    bath = d.DrudeLorentzBath(reorganization_energy=energy, cutoff=1.0, temperature=0.5)
    cpu_energy = energy.detach().cpu().clone().requires_grad_(args.gradient)
    cpu_bath = d.DrudeLorentzBath(
        reorganization_energy=cpu_energy, cutoff=1.0, temperature=0.5
    )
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
    result = fq.run(
        model(bath),
        solver=d.DQME(
            tolerance=1e-6,
            integrator="runge-kutta" if args.rk4 else "krylov-exponential",
        ),
        options=fq.ExecutionOptions(device=device, require_gradients=args.gradient),
        **request,
    )
    print(result.convergence)
    assert result.convergence.converged
    assert result.density_matrices.device.type == device
    if args.gradient:
        selected = result.convergence
        fixed = fq.run(
            model(cpu_bath.decompose("pade", order=selected.accuracy.bath_order)),
            solver=d.DQME(
                max_tier=selected.selected_tier,
                integrator="krylov-exponential",
                solve_tolerance=1e-10,
            ),
            **request,
        )
        (gradient,) = torch.autograd.grad(result.expectation()[-1], energy)
        (expected,) = torch.autograd.grad(fixed.expectation()[-1], cpu_energy)
        print(
            f"Final Z gradient {float(gradient):.9g}, absolute difference from fixed CPU solve {float((gradient.cpu()-expected).abs()):.4g}"
        )
        torch.testing.assert_close(gradient.cpu(), expected, rtol=0, atol=1e-6)
    with torch.no_grad():
        reference = fq.run(
            model(cpu_bath.decompose("pade", order=9)),
            solver=d.DQME(
                max_tier=6, integrator="krylov-exponential", solve_tolerance=1e-10
            ),
            **request,
        )
    actual = result.expectation().detach().cpu()
    error = float((actual - reference.expectation()).abs().max())
    print(f"Maximum Z difference from Padé order 9, tier 6 = {error:.4g}")
    torch.testing.assert_close(actual, reference.expectation(), atol=1e-6, rtol=0)


if __name__ == "__main__":
    main()
