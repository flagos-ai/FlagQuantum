"""Historical import facade for the relocated implementation."""

import torch as torch

from flagquantum.algorithms.chemistry.models.problem import (
    MolecularProblem as MolecularProblem,
)
from flagquantum.algorithms.chemistry.models.problem import (
    fermion_hamiltonian as fermion_hamiltonian,
)
from flagquantum.algorithms.chemistry.models.problem import (
    from_native_molecule as from_native_molecule,
)
