"""Ordered label universes and compact bit-mask subsets.

Derived from ``cotengra/utils.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator
from functools import reduce
from operator import or_


class BitSet:
    __slots__ = ("members", "map", "size", "infimum", "supremum", "hashkey")

    def __init__(self, it: Iterable[Hashable]) -> None:
        self.members = tuple(dict.fromkeys(it))
        self.map = {m: i for i, m in enumerate(self.members)}
        self.size = len(self.members)
        self.supremum = self.fromint(2**self.size - 1)
        self.infimum = self.fromint(0)
        self.hashkey = hash(self.members)

    def asint(self, elem: Hashable) -> int:
        return 1 << self.map[elem]

    def fromint(self, n: int) -> BitMembers:
        return BitMembers.fromint(self, n)

    def frommembers(self, it: Iterable[Hashable] = ()) -> BitMembers:
        return BitMembers.frommembers(self, it)

    __call__ = frommembers


class BitMembers:
    i: int
    bitset: BitSet
    __slots__ = ("i", "bitset")

    @classmethod
    def fromint(cls, bitset: BitSet, n: int) -> BitMembers:
        self = object.__new__(cls)
        self.bitset = bitset
        self.i = n
        return self

    @classmethod
    def frommembers(cls, bitset: BitSet, it: Iterable[Hashable] = ()) -> BitMembers:
        self = object.__new__(cls)
        self.bitset = bitset
        self.i = reduce(or_, map(self.bitset.asint, it), 0)
        return self

    def __int__(self) -> int:
        return self.i

    __hash__ = __int__

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, BitMembers)
            and self.i == other.i
            and self.bitset.members == other.bitset.members
        )

    def __len__(self) -> int:
        return self.i.bit_count()

    def __iter__(self) -> Iterator[Hashable]:
        return (
            x
            for b, x in zip(bin(self.i)[:1:-1], self.bitset.members, strict=False)
            if b == "1"
        )

    def add(self, elem: Hashable) -> None:
        self.i |= self.bitset.asint(elem)

    def clear(self) -> None:
        self.i = 0

    def copy(self) -> BitMembers:
        return self.bitset.fromint(self.i)

    def __bool__(self) -> bool:
        return self.i != 0

    def __contains__(self, elem: Hashable) -> bool:
        return bool(self.i & self.bitset.asint(elem))

    def discard(self, elem: Hashable) -> None:
        self.i &= self.bitset.supremum.i - self.bitset.asint(elem)

    def remove(self, elem: Hashable) -> None:
        if elem not in self:
            raise KeyError
        self.discard(elem)

    def difference_update(self, *others: BitMembers) -> None:
        for other in others:
            self.i &= ~other.i

    def __isub__(self, other: BitMembers) -> BitMembers:
        self.difference_update(other)
        return self

    def difference(self, *others: BitMembers) -> BitMembers:
        bm = self.copy()
        bm.difference_update(*others)
        return bm

    def __sub__(self, other: BitMembers) -> BitMembers:
        return self.difference(other)

    def intersection_update(self, *others: BitMembers) -> None:
        for other in others:
            self.i &= other.i

    def __iand__(self, other: BitMembers) -> BitMembers:
        self.intersection_update(other)
        return self

    def intersection(self, *others: BitMembers) -> BitMembers:
        bm = self.copy()
        bm.intersection_update(*others)
        return bm

    def __and__(self, other: BitMembers) -> BitMembers:
        return self.intersection(other)

    def isdisjoint(self, other: BitMembers) -> bool:
        return not self.i & other.i

    def issubset(self, other: BitMembers) -> bool:
        return self.i & other.i == self.i

    def issuperset(self, other: BitMembers) -> bool:
        return self.i | other.i == self.i

    def symmetric_difference_update(self, other: BitMembers) -> None:
        self.i ^= other.i

    def __ixor__(self, other: BitMembers) -> BitMembers:
        self.symmetric_difference_update(other)
        return self

    def symmetric_difference(self, other: BitMembers) -> BitMembers:
        return self.bitset.fromint(self.i ^ other.i)

    def __xor__(self, other: BitMembers) -> BitMembers:
        return self.symmetric_difference(other)

    def update(self, *others: BitMembers) -> None:
        self.i = reduce(or_, (o.i for o in others), self.i)

    def __ior__(self, other: BitMembers) -> BitMembers:
        self.update(other)
        return self

    def union(self, *others: BitMembers) -> BitMembers:
        return self.bitset.fromint(reduce(or_, (o.i for o in others), self.i))

    def __or__(self, other: BitMembers) -> BitMembers:
        return self.union(other)

    def __repr__(self) -> str:
        return f"<BitMembers({list(self)})>"
