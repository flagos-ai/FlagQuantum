"""Cross-check geometry units and total energies of a neutral singlet."""

import pytest
import torch

from examples.algorithms.h2_geometry_vqe import pair_energy, solve
from flagquantum.algorithms.chemistry.molecular import create_molecular_hamiltonian
from flagquantum.algorithms.chemistry.molecular.integrals import MolecularGeometry
from flagquantum.errors import ValidationError

pytestmark = pytest.mark.unit


def test_angstrom_and_bohr_inputs_agree() -> None:
    angstrom = MolecularGeometry.from_angstrom([("H", (0, 0, 0)), ("H", (0, 0, 0.74))])
    bohr = MolecularGeometry.from_bohr(
        zip(["H", "H"], [(0, 0, 0), (0, 0, 1.39839733222307)], strict=True)
    )
    assert bohr.coordinates[1][2] == pytest.approx(0.74, abs=1e-10)
    system = create_molecular_hamiltonian(bohr)
    hf, vqe, fci = solve(angstrom)
    assert hf == pytest.approx(system.hf_energy, abs=1e-9)
    assert pair_energy(torch.tensor(0.0), system.hamiltonian).item() == pytest.approx(
        hf, abs=1e-9
    )
    assert fci - 1e-10 <= vqe < fci + 0.001
    assert vqe < hf


def test_reference_geometry_in_existing_rhf_table() -> None:
    geometry = MolecularGeometry.from_angstrom(
        [("H", (0, 0, 0)), ("H", (0, 0, 0.7414))]
    )
    hf, vqe, _ = solve(geometry)
    assert hf == pytest.approx(-1.1166843871, abs=1e-7)
    assert vqe == pytest.approx(-1.1372701747, abs=1e-6)


@pytest.mark.parametrize("xyz", [(0, 1), (0, 0, float("inf"))])
def test_rejects_invalid_bohr_coordinates(xyz) -> None:
    with pytest.raises(ValidationError):
        MolecularGeometry.from_bohr([("H", xyz)])
