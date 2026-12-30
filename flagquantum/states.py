"""Dimension-aware product-state inputs for physical registers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = [
    "basis",
    "plus",
    "minus",
    "vacuum",
    "fock",
    "coherent",
    "thermal",
    "spin",
    "maximally_mixed",
]


@dataclass(frozen=True, slots=True, eq=False)
class LocalState:
    """One ket or density matrix with dimension supplied by its site."""

    kind: str
    value: Any = None

    def to_tensor(
        self,
        dim: int,
        *,
        dtype: torch.dtype | None = None,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Materialize a normalized ket or density matrix, defaulting to complex128."""
        from .simulation.dynamics.states import materialize

        return materialize(self, dim, dtype=dtype, device=device)


def basis(index: int) -> LocalState:
    """Computational basis ket, indexed from zero."""
    if type(index) is not int or index < 0:
        raise ValueError("basis index must be a nonnegative integer")
    return LocalState("basis", index)


def plus() -> LocalState:
    """Positive X eigenstate of a two-level site."""
    return LocalState("plus")


def minus() -> LocalState:
    """Negative X eigenstate of a two-level site."""
    return LocalState("minus")


def vacuum() -> LocalState:
    """Zero-particle ket."""
    return basis(0)


def fock(n: int) -> LocalState:
    """Ket with exactly n particles."""
    return basis(n)


def coherent(alpha: complex | torch.Tensor) -> LocalState:
    """Normalized projection of a coherent state onto the retained levels."""
    return LocalState("coherent", alpha)


def thermal(nbar: float | torch.Tensor) -> LocalState:
    """Truncated geometric distribution with untruncated mean nbar."""
    return LocalState("thermal", nbar)


def spin(m: float) -> LocalState:
    """Spin projection m in the descending magnetic basis."""
    return LocalState("spin", m)


def maximally_mixed() -> LocalState:
    """Identity divided by the local dimension."""
    return LocalState("maximally_mixed")
