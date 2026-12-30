"""Native fermion operators on integer modes or physical register sites."""

from .core._register import Register, RegisterIndex
from .core.operators import fermion as _native
from .core.operators.local import LocalObservable, local

__all__ = ["annihilate", "create", "number"]


def annihilate(
    target: int | Register | RegisterIndex,
) -> _native.FermionOperator | LocalObservable:
    """Build the fermion annihilate operator on one mode."""
    if isinstance(target, (Register, RegisterIndex)):
        return local(target, "fermion_annihilate")
    return _native.annihilate(target)


def create(
    target: int | Register | RegisterIndex,
) -> _native.FermionOperator | LocalObservable:
    """Build the fermion create operator on one mode."""
    if isinstance(target, (Register, RegisterIndex)):
        return local(target, "fermion_create")
    return _native.create(target)


def number(
    target: int | Register | RegisterIndex,
) -> _native.FermionOperator | LocalObservable:
    """Build the fermion number operator on one mode."""
    if isinstance(target, (Register, RegisterIndex)):
        return local(target, "fermion_number")
    return _native.number(target)
