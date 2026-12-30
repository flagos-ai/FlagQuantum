"""Native boson operators on integer modes or physical register sites."""

from .core._register import Register, RegisterIndex
from .core.operators import boson as _native
from .core.operators.local import LocalObservable, local

__all__ = ["annihilate", "create", "number", "position", "momentum"]


def annihilate(
    target: int | Register | RegisterIndex,
) -> _native.BosonOperator | LocalObservable:
    """Build the boson annihilate operator on one mode."""
    if isinstance(target, (Register, RegisterIndex)):
        return local(target, "boson_annihilate")
    return _native.annihilate(target)


def create(
    target: int | Register | RegisterIndex,
) -> _native.BosonOperator | LocalObservable:
    """Build the boson create operator on one mode."""
    if isinstance(target, (Register, RegisterIndex)):
        return local(target, "boson_create")
    return _native.create(target)


def number(
    target: int | Register | RegisterIndex,
) -> _native.BosonOperator | LocalObservable:
    """Build the boson number operator on one mode."""
    if isinstance(target, (Register, RegisterIndex)):
        return local(target, "boson_number")
    return _native.number(target)


def position(
    target: int | Register | RegisterIndex,
) -> _native.BosonOperator | LocalObservable:
    """Build the boson position operator on one mode."""
    if isinstance(target, (Register, RegisterIndex)):
        return local(target, "boson_position")
    return _native.position(target)


def momentum(
    target: int | Register | RegisterIndex,
) -> _native.BosonOperator | LocalObservable:
    """Build the boson momentum operator on one mode."""
    if isinstance(target, (Register, RegisterIndex)):
        return local(target, "boson_momentum")
    return _native.momentum(target)
