"""Compare a geometry-derived four-qubit H2 VQE with fixed-sector FCI.

Run with python -m examples.algorithms.h2_geometry_vqe.
"""

from __future__ import annotations

import torch

import flagquantum as fq
from flagquantum.algorithms.chemistry.molecular import create_molecular_hamiltonian
from flagquantum.algorithms.chemistry.molecular.integrals import MolecularGeometry


def pair_energy(angle: torch.Tensor, observable: fq.Observable) -> torch.Tensor:
    """Mix the closed-shell determinants |1100> and |0011> at fixed particle number."""
    c = fq.Circuit(4, dtype=torch.complex128)
    c.ry(0, angle).cx(0, 1).cx(0, 2).cx(0, 3).x(0).x(1)
    return fq.run(c, outputs=fq.expectation(observable)).expectation().reshape(())


def solve(geometry: MolecularGeometry) -> tuple[float, float, float]:
    """Return RHF, variational and fixed-sector FCI total energies in hartree."""
    if geometry.symbols != ("H", "H"):
        raise ValueError("the two-determinant example requires H2")
    system = create_molecular_hamiltonian(
        geometry, basis="sto-3g", charge=0, multiplicity=1
    )
    if system.fci_energy is None:
        raise RuntimeError("the H2 calculation requires an FCI reference")
    angle = torch.zeros((), dtype=torch.float64, requires_grad=True)
    for _ in range(24):
        energy = pair_energy(angle, system.hamiltonian)
        (gradient,) = torch.autograd.grad(energy, angle)
        with torch.no_grad():
            angle.sub_(0.5 * gradient)
    # The observable carries nuclear repulsion already.
    final = pair_energy(angle.detach(), system.hamiltonian)
    return system.hf_energy, final.item(), system.fci_energy


if __name__ == "__main__":
    molecule = MolecularGeometry.from_angstrom([("H", (0, 0, 0)), ("H", (0, 0, 0.74))])
    hf, vqe, fci = solve(molecule)
    print("premise: H2 at 0.74 angstrom in a fixed two-electron sector.\n")
    print(f"H2/STO-3G (Ha)  RHF {hf:.9f}  VQE {vqe:.9f}  FCI {fci:.9f}")
    print(f"VQE error {1000 * (vqe - fci):.6f} mHa")
