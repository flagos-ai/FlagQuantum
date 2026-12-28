"""Real sums of products on distinct finite-dimensional subsystems."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from flagquantum._register import Register, RegisterIndex

if TYPE_CHECKING:
    import torch


def scalar(value: Any) -> None:
    if type(value) in (int, float) and math.isfinite(value):
        return
    if (
        hasattr(value, "is_floating_point")
        and value.is_floating_point()
        and value.ndim == 0
        and value.detach().isfinite().item()
    ):
        return
    raise ValueError("expected a finite real scalar")


@dataclass(frozen=True, slots=True, eq=False)
class Factor:
    target: int | RegisterIndex
    kind: str
    args: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.target, RegisterIndex) and (
            type(self.target) is not int or self.target < 0
        ):
            raise ValueError("Expected a register element or nonnegative site index")


@dataclass(frozen=True, slots=True, eq=False)
class Term:
    weight: float | torch.Tensor
    factors: tuple[Factor, ...]

    def __post_init__(self) -> None:
        scalar(self.weight)
        if len({f.target for f in self.factors}) != len(self.factors):
            raise ValueError("Tensor products require disjoint subsystems")


@dataclass(frozen=True, slots=True, eq=False)
class LocalObservable:
    """A sum of Hermitian products. Both * and @ combine disjoint supports."""

    terms: tuple[Term, ...]

    def __post_init__(self) -> None:
        if not self.terms:
            raise ValueError("An observable requires at least one term")

    def __add__(self, other: object) -> LocalObservable:
        rhs = as_local(other)
        return LocalObservable(self.terms + rhs.terms)

    def __radd__(self, other: object) -> LocalObservable:
        if type(other) is int and other == 0:
            return self
        return as_local(other) + self

    def __neg__(self) -> LocalObservable:
        return self * -1

    def __sub__(self, other: object) -> LocalObservable:
        return self + (-as_local(other))

    def __rsub__(self, other: object) -> LocalObservable:
        return as_local(other) + (-self)

    def __matmul__(self, other: object) -> LocalObservable:
        rhs = as_local(other)
        return LocalObservable(
            tuple(
                Term(
                    (
                        a.weight
                        if type(b.weight) in (float, int) and b.weight == 1
                        else a.weight * b.weight
                    ),
                    a.factors + b.factors,
                )
                for a in self.terms
                for b in rhs.terms
            )
        )

    def __rmatmul__(self, other: object) -> LocalObservable:
        return as_local(other) @ self

    def __mul__(self, other: Any) -> LocalObservable:
        from .observable import Observable

        if isinstance(other, (LocalObservable, Observable)):
            return self @ other
        scalar(other)
        return LocalObservable(
            tuple(
                replace(
                    t,
                    weight=(
                        other
                        if type(t.weight) in (float, int) and t.weight == 1
                        else t.weight * other
                    ),
                )
                for t in self.terms
            )
        )

    def __rmul__(self, other: Any) -> LocalObservable:
        return self * other


def as_local(value: object) -> LocalObservable:
    from .observable import Observable

    if isinstance(value, LocalObservable):
        return value
    if isinstance(value, Observable):
        return LocalObservable(
            tuple(
                Term(t.coefficient, tuple(Factor(i, k) for i, k in t.factors))
                for t in value.terms
            )
        )
    raise TypeError("Expected an observable")


def local(
    target: int | RegisterIndex | Register, kind: str, *args: Any
) -> LocalObservable:
    if isinstance(target, Register):
        if len(target) != 1:
            raise ValueError("index a multi-site register explicitly, e.g. register[0]")
        target = target[0]
    return LocalObservable((Term(1.0, (Factor(target, kind, args),)),))


def Sx(target: int | RegisterIndex | Register) -> LocalObservable:  # noqa: N802
    """Spin X with spin (d-1)/2 in units of hbar."""
    return local(target, "sx")


def Sy(target: int | RegisterIndex | Register) -> LocalObservable:  # noqa: N802
    """Spin Y in the descending magnetic basis."""
    return local(target, "sy")


def Sz(target: int | RegisterIndex | Register) -> LocalObservable:  # noqa: N802
    """Spin Z with eigenvalues s, s-1, ..., -s."""
    return local(target, "sz")
