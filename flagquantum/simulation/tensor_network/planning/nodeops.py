"""Node operations for contraction trees.

Derived from ``cotengra/nodeops.py`` in cotengra 0.8.3, Copyright
(c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: adapted to FlagQuantum's package layout and type annotations.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import reduce
from operator import or_
from typing import Any


class NodeOpsFrozenset:
    """Namespace for interacting with ``frozenset[int]`` tree nodes."""

    __slots__ = ()

    def copy(self):
        return self

    node_type = frozenset
    node_size = len
    node_from_seq = frozenset
    new_node_for_seq = node_from_seq

    @staticmethod
    def node_from_single(x):
        return frozenset((x,))

    @staticmethod
    def node_supremum(size):
        return frozenset(range(size))

    @staticmethod
    def node_get_single_el(node):
        return next(iter(node))

    @staticmethod
    def node_tie_breaker(x):
        return -min(x)

    @staticmethod
    def is_valid_node(node):
        try:
            if not isinstance(node, frozenset):
                return False
            el = next(iter(node))
            if not isinstance(el, int):
                return False
            return True
        except TypeError:
            return False

    @staticmethod
    def node_union(x, y):
        return x | y

    @staticmethod
    def node_union_it(bs):
        b0, *bs = bs
        return b0.union(*bs)

    new_node_for_union = node_union_it

    @staticmethod
    def node_issubset(x, y):
        return x.issubset(y)

    @staticmethod
    def is_leaf(node):
        return len(node) == 1

    @staticmethod
    def is_supremum(node, n_inputs):
        return len(node) == n_inputs


class BitSetInt(int):
    """A compact bitset for dense sets of integer node ids."""

    __slots__ = ()

    def __new__(cls, it=0):
        if isinstance(it, int):
            i = it
        else:
            i = reduce(or_, (1 << i for i in it), 0)
        return super().__new__(cls, i)

    def __hash__(self):
        return self ^ self.bit_length()

    @classmethod
    def infimum(cls):
        return super().__new__(cls, 0)

    @classmethod
    def supremum(cls, size):
        return super().__new__(cls, (1 << size) - 1)

    def __len__(self):
        return self.bit_count()

    def iter_sparse(self):
        x = self
        while x:
            i = x.bit_length() - 1
            yield i
            x ^= 1 << i

    def iter_dense(self):
        return (x for x, b in enumerate(bin(self)[:1:-1]) if b == "1")

    def iter_numpy(self):
        import numpy as np

        bits = np.frombuffer(
            self.to_bytes((self.bit_length() + 7) // 8, "little"),
            dtype=np.uint8,
        )
        bits = np.unpackbits(bits, bitorder="little")
        return np.flatnonzero(bits)

    def __iter__(self) -> Iterator[int]:
        n = self.bit_length()
        k = self.bit_count()

        if n == k:
            return iter(range(n))
        if k == 1:
            return iter((self.bit_length() - 1,))
        if k < 512:
            return self.iter_sparse()

        try:
            return self.iter_numpy()
        except ImportError:
            return self.iter_dense()

    def __contains__(self, i):
        return bool(self & (1 << i))

    def __sub__(self, i):
        return BitSetInt(int.__and__(self, ~i))

    def difference(self, i):
        return self - i

    def __and__(self, i):
        return BitSetInt(int.__and__(self, i))

    def intersection(self, i):
        return self & i

    def __or__(self, i):
        return BitSetInt(int.__or__(self, i))

    def union(*it):
        return BitSetInt(reduce(int.__or__, it))

    def issubset(self, other):
        return (self & other) == self

    def __repr__(self):
        return f"BitSetInt({list(self.iter_dense())})"


class NodeOpsBitSetInt:
    """Namespace for interacting with :class:`BitSetInt` tree nodes."""

    __slots__ = ()

    def copy(self):
        return self

    node_type = BitSetInt
    node_size = BitSetInt.__len__
    node_from_seq = BitSetInt
    new_node_for_seq = node_from_seq

    @staticmethod
    def node_from_single(x):
        return BitSetInt(1 << x)

    @staticmethod
    def node_supremum(size):
        return BitSetInt.supremum(size)

    @staticmethod
    def node_get_single_el(node):
        return node.bit_length() - 1

    @staticmethod
    def node_tie_breaker(x):
        return -x

    @staticmethod
    def is_valid_node(node):
        try:
            return isinstance(node, BitSetInt)
        except TypeError:
            return False

    @staticmethod
    def node_union(x, y):
        return BitSetInt(int.__or__(x, y))

    @staticmethod
    def node_union_it(bs):
        b0, *bs = bs
        return b0.union(*bs)

    new_node_for_union = node_union_it

    @staticmethod
    def node_issubset(x, y):
        return (x & y) == x

    @staticmethod
    def is_leaf(node):
        return node.bit_count() == 1

    @staticmethod
    def is_supremum(node, n_inputs):
        return node == BitSetInt.supremum(n_inputs)


class NodeOpsSSA:
    """Namespace for single-static-assignment integer tree nodes."""

    __slots__ = ("ssa", "N")

    def __init__(self, n_inputs):
        self.ssa = n_inputs + 1
        self.N = n_inputs

    def copy(self):
        new = object.__new__(NodeOpsSSA)
        new.ssa = self.ssa
        new.N = self.N
        return new

    def get_next_ssa(self):
        p = self.ssa
        self.ssa += 1
        return p

    node_type = int

    def node_size(self, node):
        raise NotImplementedError

    def node_from_single(self, x):
        return x

    def node_supremum(self, size):
        return size

    def node_get_single_el(self, node):
        return node

    def node_tie_breaker(self, x):
        return -x

    def is_valid_node(self, node):
        return isinstance(node, int)

    def node_union(self, x, y):
        raise NotImplementedError

    def node_union_it(self, bs):
        raise NotImplementedError

    def new_node_for_union(self, nodes):
        return self.get_next_ssa()

    def node_from_seq(self, seq):
        raise NotImplementedError

    def new_node_for_seq(self, seq):
        return self.get_next_ssa()

    def node_issubset(self, x, y):
        raise NotImplementedError

    def is_leaf(self, node):
        return 0 <= node < self.N

    def is_supremum(self, node, n_inputs):
        return node == n_inputs


nodeops_frozenset = NodeOpsFrozenset()
nodeops_bitsetint = NodeOpsBitSetInt()


def get_nodeops(node_type_str: str, n_inputs: int | None = None) -> Any:
    """Return the node operations namespace for ``node_type_str``."""

    if node_type_str == "auto":
        node_type_str = "ssa"

    if node_type_str == "frozenset[int]":
        return nodeops_frozenset
    if node_type_str == "BitSetInt":
        return nodeops_bitsetint
    if node_type_str == "ssa":
        return NodeOpsSSA(n_inputs)
    raise ValueError(f"Unknown node type: {node_type_str}")


__all__ = [
    "BitSetInt",
    "NodeOpsBitSetInt",
    "NodeOpsFrozenset",
    "NodeOpsSSA",
    "get_nodeops",
    "nodeops_bitsetint",
    "nodeops_frozenset",
]
