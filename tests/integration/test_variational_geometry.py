"""Compare reoptimized H2 VQE derivatives with a fixed-sector reference."""

import pytest
import torch

from examples.algorithms.h2_geometry_vqe import solve
from flagquantum.algorithms.chemistry.molecular import create_molecular_hamiltonian
from flagquantum.algorithms.chemistry.molecular.geometry import (
    nuclear_gradient,
    optimize_geometry,
)
from flagquantum.algorithms.chemistry.molecular.integrals import MolecularGeometry

pytestmark = pytest.mark.integration


def test_relaxed_vqe_gradient_and_descent():
    def atoms(r):
        return MolecularGeometry.from_bohr([("H", (0, 0, 0)), ("H", (0, 0, r))])

    def energy(g):
        return solve(g)[1]

    r = 1.6
    h = 0.0005
    plus, minus = [
        create_molecular_hamiltonian(atoms(r + d)).fci_energy for d in (h, -h)
    ]
    grad = nuclear_gradient(atoms(r), energy)
    assert grad[1, 2].item() == pytest.approx((plus - minus) / (2 * h), abs=2e-6)
    torch.testing.assert_close(
        grad.sum(0), torch.zeros(3, dtype=torch.float64), atol=1e-8, rtol=0
    )
    result = optimize_geometry(atoms(r), energy, max_steps=1)
    assert result.energies[-1] < result.energies[0]
