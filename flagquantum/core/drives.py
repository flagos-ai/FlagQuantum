"""Symbolic sums of static and classically driven Hamiltonian terms."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class _Sum:
    __slots__ = ()

    def __add__(self, other: object) -> DrivenHamiltonian:
        return DrivenHamiltonian(_terms(self) + _terms(other))

    def __radd__(self, other: object) -> DrivenHamiltonian:
        return DrivenHamiltonian(_terms(other) + _terms(self))


@dataclass(frozen=True, slots=True, eq=False)
class TimeDependent(_Sum):
    """One Hermitian operator multiplied by a real scalar function of time."""

    operator: Any
    coefficient: Callable[[Any], Any]

    def __post_init__(self) -> None:
        if not callable(self.coefficient):
            raise TypeError("coefficient must be a function of time")


@dataclass(frozen=True, slots=True, eq=False)
class DrivenHamiltonian(_Sum):
    terms: tuple[Any, ...]


def _terms(value: object) -> tuple[Any, ...]:
    if isinstance(value, DrivenHamiltonian):
        return value.terms
    if type(value) is int and value == 0:
        return ()
    return (value,)
