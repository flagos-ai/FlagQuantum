"""Checkpoint a cavity and evaluate its two-time correlations."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import flagquantum as fq


def main() -> None:
    d = fq.dynamics
    cavity = fq.Register(1, dim=4, name="cavity")
    a = fq.boson.annihilate(cavity)
    system = d.OpenQuantumSystem(
        registers=[cavity],
        hamiltonian=1.2 * a.dag() * a,
        coupling=a + a.dag(),
        bath=d.BosonicBath(eta=[0.1 - 0.02j], gamma=[1.0]),
        collapse_ops=[0.2 * a],
    )
    solver = d.DQME(max_tier=3, store_hierarchy="all")
    times = torch.linspace(0, 2, 201, dtype=torch.float64)
    result = fq.run(
        system,
        solver=solver,
        initial_state={cavity: fq.states.fock(1)},
        times=times[:101],
    )
    continued = result.resume(times=times[100:])
    with TemporaryDirectory() as directory:
        path = Path(directory) / "cavity.pt"
        result.checkpoint().save(path)
        restored = fq.run(
            system,
            solver=solver,
            initial_state=d.HierarchyState.load(path),
            times=times[100:],
        )
    torch.testing.assert_close(continued.density_matrices, restored.density_matrices)
    corr = result.correlation(a.dag(), a, t=0.5, delays=times)
    torch.testing.assert_close(corr.values[0].real, result.expectation(a.dag() * a)[50])
    omega, spectrum = corr.spectrum()
    print(corr.values[0], omega.shape, spectrum.shape)


if __name__ == "__main__":
    main()
