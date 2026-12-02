"""Coherent selection components and historical chemistry exports."""

from .select_pauli_lcu import SelectPauliLCU
from .selected_majorana_fermion import SelectedMajoranaFermion

__all__ = [
    "SelectPauliLCU",
    "SelectSparse",
    "SelectTHC",
    "SelectedMajoranaFermion",
    "THCRotations",
]


def __getattr__(name: str):
    if name == "SelectSparse":
        from flagquantum.algorithms.chemistry.sparse.select_sparse import SelectSparse

        return SelectSparse
    if name == "SelectTHC":
        from flagquantum.algorithms.chemistry.factorization.select_thc import SelectTHC

        return SelectTHC
    if name == "THCRotations":
        from flagquantum.algorithms.chemistry.factorization.thc_rotations import (
            THCRotations,
        )

        return THCRotations
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
