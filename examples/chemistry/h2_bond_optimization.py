"""Find the H2 RHF stationary bond length using a bracketed nuclear derivative."""

from flagquantum.ecosystem.chemistry.pyscf import rhf_energy_gradient


def optimize_bond() -> list[tuple[float, float, float]]:
    """Return (angstrom, hartree, hartree/Bohr) rows through gradient convergence."""
    history = []

    def evaluate(distance: float) -> float:
        energy, gradient = rhf_energy_gradient(
            [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, distance))]
        )
        slope = gradient[1, 2].item()
        history.append((distance, energy, slope))
        return slope

    low, high = 0.5, 1.0
    if not evaluate(low) < 0 < evaluate(high):
        raise RuntimeError("the interval does not bracket an RHF minimum")
    for _ in range(32):
        middle = (low + high) / 2
        slope = evaluate(middle)
        if abs(slope) < 1e-6:
            return history
        if slope < 0:
            low = middle
        else:
            high = middle
    raise RuntimeError("bond derivative did not converge within 32 steps")


if __name__ == "__main__":
    print("R (angstrom)   E (Ha)     dE/dR (Ha/Bohr)")
    for r, e, g in optimize_bond():
        print(f"{r:.7f}  {e:.9f}  {g:.8f}")
    print("Stopped at |dE/dR| < 1e-6 Ha/Bohr")
