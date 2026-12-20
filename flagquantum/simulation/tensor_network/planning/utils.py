"""Torch-free planning utilities compatible with cotengra 0.8.3.

Derived from ``cotengra/utils.py`` in cotengra 0.8.3, Copyright
(c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: restricted to the pure-Python planning surface and adapted to
FlagQuantum's package layout. See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import collections
import itertools
import math
import operator
import random
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import lru_cache, partial
from typing import Any, TypeVar


def getter(index):
    """Adapted from ``toolz``."""

    if isinstance(index, list):
        if len(index) == 1:
            index = index[0]
            return lambda x: (x[index],)
        if index:
            return operator.itemgetter(*index)
        return lambda x: ()
    return operator.itemgetter(index)


def groupby(key, seq):
    """Adapted from ``toolz``."""

    if not callable(key):
        key = getter(key)
    d = collections.defaultdict(lambda: [].append)
    for item in seq:
        d[key(item)](item)
    return {k: v.__self__ for k, v in d.items()}


def interleave(seqs):
    """Adapted from ``toolz``."""

    iters = itertools.cycle(map(iter, seqs))
    while True:
        try:
            for itr in iters:
                yield next(itr)
            return
        except StopIteration:
            predicate = partial(operator.is_not, itr)
            iters = itertools.cycle(itertools.takewhile(predicate, iters))


T = TypeVar("T")


def unique(it: Iterable[T]) -> Iterator[T]:
    yield from dict.fromkeys(it)


def deprecated(
    fn: Callable[..., Any], old_name: str, new_name: str
) -> Callable[..., Any]:
    def new_fn(*args: Any, **kwargs: Any) -> Any:
        import warnings

        warnings.warn(
            f"The {old_name} function is deprecated in favor of {new_name}",
            Warning,
        )
        return fn(*args, **kwargs)

    return new_fn


def prod(it: Iterable[Any]) -> Any:
    x = 1
    for i in it:
        x *= i
    return x


class OrderedSet:
    """A deterministic ordered set backed by dictionary keys."""

    __slots__ = ("_d",)

    def __init__(self, it: Iterable[Any] = ()) -> None:
        self._d = dict.fromkeys(it)

    @classmethod
    def _from_dict(cls, d):
        obj = object.__new__(oset)
        obj._d = d
        return obj

    @classmethod
    def from_dict(cls, d):
        return oset._from_dict(d.copy())

    def copy(self):
        return oset.from_dict(self._d)

    def add(self, k: Any) -> None:
        self._d[k] = None

    def discard(self, k: Any) -> None:
        self._d.pop(k, None)

    def remove(self, k):
        self._d.pop(k)

    def clear(self):
        self._d.clear()

    def update(self, *others):
        for o in others:
            self._d.update(o._d)

    def union(self, *others):
        u = self.copy()
        u.update(*others)
        return u

    def intersection_update(self, *others):
        if len(others) > 1:
            si = set.intersection(*(set(o._d) for o in others))
        else:
            si = others[0]._d
        self._d = {k: None for k in self._d if k in si}

    def intersection(self, *others):
        n_others = len(others)
        if n_others == 0:
            return self.copy()
        if n_others == 1:
            si = others[0]._d
        else:
            si = set.intersection(*(set(o._d) for o in others))
        return oset._from_dict({k: None for k in self._d if k in si})

    def difference_update(self, *others):
        if len(others) > 1:
            su = set.union(*(set(o._d) for o in others))
        else:
            su = others[0]._d
        self._d = {k: None for k in self._d if k not in su}

    def difference(self, *others):
        if len(others) > 1:
            su = set.union(*(set(o._d) for o in others))
        else:
            su = others[0]._d
        return oset._from_dict({k: None for k in self._d if k not in su})

    def symmetric_difference(self, other):
        return oset._from_dict(
            {
                k: None
                for k in itertools.chain(self._d, other._d)
                if (k not in self._d) or (k not in other)
            }
        )

    def __eq__(self, other):
        if isinstance(other, oset):
            return self._d == other._d
        return False

    def __or__(self, other):
        return self.union(other)

    def __ior__(self, other):
        self.update(other)
        return self

    def __and__(self, other):
        return self.intersection(other)

    def __iand__(self, other):
        self.intersection_update(other)
        return self

    def __sub__(self, other):
        return self.difference(other)

    def __isub__(self, other):
        self.difference_update(other)
        return self

    def __len__(self):
        return self._d.__len__()

    def __iter__(self):
        return self._d.__iter__()

    def __contains__(self, x):
        return self._d.__contains__(x)

    def __repr__(self):
        return f"oset({list(self._d)})"


oset = OrderedSet


class MaxCounter:
    """Track the maximum in a changing multiset."""

    __slots__ = ("_c", "_max_element")

    def __init__(self, it: Any = None) -> None:
        self._c: collections.Counter[Any] = collections.Counter(it)
        self._max_element = -float("inf") if it is None else max(self._c)

    def copy(self):
        new = object.__new__(MaxCounter)
        new._max_element = self._max_element
        new._c = self._c.copy()
        return new

    def discard(self, x):
        cnt = self._c[x]
        if cnt <= 1:
            del self._c[x]
            if x == self._max_element:
                try:
                    self._max_element = max(self._c)
                except ValueError:
                    self._max_element = -float("inf")
        else:
            self._c[x] = cnt - 1

    def add(self, x):
        self._c[x] += 1
        self._max_element = max(self._max_element, x)

    def max(self):
        return self._max_element


def get_rng(seed: Any = None) -> Any:
    """Resolve a seed into Python's module or a :class:`random.Random`."""

    if seed is None or seed is random or isinstance(seed, random.Random):
        return random if seed is None else seed
    return random.Random(seed)


class GumbelBatchedGenerator:
    """Non-numpy Gumbel number generator."""

    def __init__(self, seed=None):
        self.rng = get_rng(seed)

    def __call__(self):
        return -math.log(-math.log(self.rng.random()))


class BadTrialError(Exception):
    """Indicate that a trial contraction tree was bad."""


BadTrial = BadTrialError


def compute_size_by_dict(indices: Iterable[Any], size_dict: Mapping[Any, int]) -> int:
    d = 1
    for i in indices:
        d *= size_dict[i]
    return d


_einsum_symbols_base = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


@lru_cache(2**14)
def get_symbol(i: int) -> str:
    if i < 52:
        return _einsum_symbols_base[i]

    i += 140
    if i >= 55296:
        i += 2048
    return chr(i)


def get_symbol_map(inputs):
    symbol_map = {}
    c = 0
    for term in inputs:
        for ind in term:
            if ind not in symbol_map:
                if ind is ...:
                    symbol_map[ind] = "..."
                else:
                    symbol_map[ind] = get_symbol(c)
                    c += 1
    return symbol_map


def find_output_str(lhs):
    tmp_lhs = lhs.replace(",", "")
    return "".join(s for s in sorted(set(tmp_lhs)) if tmp_lhs.count(s) == 1)


def eq_to_inputs_output(eq):
    lhs, *rhs = eq.split("->")
    inputs = tuple(map(tuple, lhs.split(",")))
    if rhs:
        output = tuple(rhs[0])
    else:
        output = tuple(find_output_str(lhs))
    return inputs, output


def inputs_output_to_eq(inputs: Any, output: Any, canonicalize: bool = False) -> str:
    if canonicalize:
        ind_map = collections.defaultdict(map(get_symbol, itertools.count()).__next__)
        inputs = (map(ind_map.__getitem__, term) for term in inputs)
        output = tuple(map(ind_map.__getitem__, output))

    return f"{','.join(map(''.join, inputs))}->{''.join(output)}"


__all__ = [
    "BadTrial",
    "GumbelBatchedGenerator",
    "MaxCounter",
    "compute_size_by_dict",
    "deprecated",
    "eq_to_inputs_output",
    "find_output_str",
    "get_rng",
    "get_symbol",
    "get_symbol_map",
    "getter",
    "groupby",
    "inputs_output_to_eq",
    "interleave",
    "oset",
    "prod",
    "unique",
]
