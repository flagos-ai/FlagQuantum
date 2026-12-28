"""Check optional molecular gradients and active-space energies independently."""

import importlib.util

import pytest
import torch

from examples.algorithms.h2_bond_optimization import optimize_bond
from flagquantum.algorithms.chemistry.models.active_space import select_active_space
from flagquantum.algorithms.chemistry.models.problem import fermion_hamiltonian
from flagquantum.algorithms.chemistry.molecular import exact_ground_state_energy
from flagquantum.algorithms.chemistry.molecular.integrals import BOHR_RADIUS
from flagquantum.ecosystem.chemistry.pyscf import (
    build_molecular_problem,
    rhf_energy_gradient,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        importlib.util.find_spec("pyscf") is None, reason="requires chemistry-pyscf"
    ),
]


@pytest.mark.parametrize("distance", [0.6, 0.74, 1.1])
def test_gradient_units_and_translation(distance: float) -> None:
    def atoms(r):
        return [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, r))]

    energy, gradient = rhf_energy_gradient(atoms(distance))
    assert energy == pytest.approx(
        build_molecular_problem(atoms(distance)).reference_energy, abs=1e-10
    )
    torch.testing.assert_close(
        gradient.sum(dim=0), torch.zeros(3, dtype=torch.float64), atol=1e-9, rtol=0
    )
    errors = []
    for h in (0.002, 0.001):
        plus, minus = [
            build_molecular_problem(
                atoms(distance + step * BOHR_RADIUS)
            ).reference_energy
            for step in (h, -h)
        ]
        errors.append(abs((plus - minus) / (2 * h) - gradient[1, 2].item()))
    assert errors[1] < errors[0] < 1e-4


def test_h2_bond_minimum():
    history = optimize_bond()
    r, energy, gradient = history[-1]
    assert 0.70 < r < 0.73 and abs(gradient) < 1e-6
    assert energy < min(history[0][1], history[1][1])


def test_lih_frozen_core_against_casci():
    from pyscf import gto, mcscf, scf

    atoms = [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.6))]
    system = build_molecular_problem(atoms)
    active = select_active_space(system, active_orbitals=[1, 2], frozen_occupied=[0])
    sub = active.problem
    assert sub.n_electrons == 2 and sub.orbital_labels == (1, 2)
    op = fermion_hamiltonian(sub)
    assert op.is_hermitian()
    energy = exact_ground_state_energy(op, n_electrons=2, n_orbitals=2)
    reference = scf.RHF(gto.M(atom=atoms, basis="sto-3g", verbose=0))
    reference.conv_tol = 1e-10
    reference.kernel()
    assert reference.converged
    cas = mcscf.CASCI(reference, 2, 2)
    expected = cas.kernel()[0]
    assert energy == pytest.approx(expected, abs=1e-7)
