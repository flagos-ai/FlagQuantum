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
from contextvars import ContextVar
from functools import lru_cache, partial
from typing import Any, TypeVar

from .bit_members import BitMembers, BitSet
from .disk_dict import DiskDict


def getter(index: Any) -> Callable[[Any], Any]:
    """Adapted from ``toolz``."""

    if isinstance(index, list):
        if len(index) == 1:
            index = index[0]
            return lambda x: (x[index],)
        if index:
            return operator.itemgetter(*index)
        return lambda x: ()
    return operator.itemgetter(index)


def groupby(key: Any, seq: Iterable[Any]) -> dict[Any, list[Any]]:
    """Adapted from ``toolz``."""

    if not callable(key):
        key = getter(key)
    d: dict[Any, list[Any]] = collections.defaultdict(list)
    for item in seq:
        d[key(item)].append(item)
    return dict(d)


def interleave(seqs: Iterable[Iterable[Any]]) -> Iterator[Any]:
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
    def _from_dict(cls, d: Any) -> OrderedSet:
        obj = object.__new__(oset)
        obj._d = d
        return obj

    @classmethod
    def from_dict(cls, d: Any) -> OrderedSet:
        return oset._from_dict(d.copy())

    def copy(self) -> OrderedSet:
        return oset.from_dict(self._d)

    def add(self, k: Any) -> None:
        self._d[k] = None

    def discard(self, k: Any) -> None:
        self._d.pop(k, None)

    def remove(self, k: Any) -> None:
        self._d.pop(k)

    def clear(self) -> None:
        self._d.clear()

    def update(self, *others: Any) -> None:
        for o in others:
            self._d.update(o._d)

    def union(self, *others: Any) -> OrderedSet:
        u = self.copy()
        u.update(*others)
        return u

    def intersection_update(self, *others: Any) -> None:
        if len(others) > 1:
            si = set.intersection(*(set(o._d) for o in others))
        else:
            si = others[0]._d
        self._d = {k: None for k in self._d if k in si}

    def intersection(self, *others: Any) -> OrderedSet:
        n_others = len(others)
        if n_others == 0:
            return self.copy()
        if n_others == 1:
            si = others[0]._d
        else:
            si = set.intersection(*(set(o._d) for o in others))
        return oset._from_dict({k: None for k in self._d if k in si})

    def difference_update(self, *others: Any) -> None:
        if len(others) > 1:
            su = set.union(*(set(o._d) for o in others))
        else:
            su = others[0]._d
        self._d = {k: None for k in self._d if k not in su}

    def difference(self, *others: Any) -> OrderedSet:
        if len(others) > 1:
            su = set.union(*(set(o._d) for o in others))
        else:
            su = others[0]._d
        return oset._from_dict({k: None for k in self._d if k not in su})

    def symmetric_difference(self, other: Any) -> OrderedSet:
        return oset._from_dict(
            {
                k: None
                for k in itertools.chain(self._d, other._d)
                if (k not in self._d) or (k not in other)
            }
        )

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, oset):
            return self._d == other._d
        return False

    def __or__(self, other: Any) -> OrderedSet:
        return self.union(other)

    def __ior__(self, other: Any) -> OrderedSet:
        self.update(other)
        return self

    def __and__(self, other: Any) -> OrderedSet:
        return self.intersection(other)

    def __iand__(self, other: Any) -> OrderedSet:
        self.intersection_update(other)
        return self

    def __sub__(self, other: Any) -> OrderedSet:
        return self.difference(other)

    def __isub__(self, other: Any) -> OrderedSet:
        self.difference_update(other)
        return self

    def __len__(self) -> int:
        return self._d.__len__()

    def __iter__(self) -> Iterator[Any]:
        return self._d.__iter__()

    def __contains__(self, x: Any) -> bool:
        return self._d.__contains__(x)

    def __repr__(self) -> str:
        return f"oset({list(self._d)})"


oset = OrderedSet


class MaxCounter:
    """Track the maximum in a changing multiset."""

    __slots__ = ("_c", "_max_element")

    def __init__(self, it: Any = None) -> None:
        self._c: collections.Counter[Any] = collections.Counter(it)
        self._max_element = -float("inf") if it is None else max(self._c)

    def copy(self) -> MaxCounter:
        new = object.__new__(MaxCounter)
        new._max_element = self._max_element
        new._c = self._c.copy()
        return new

    def discard(self, x: Any) -> None:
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

    def add(self, x: Any) -> None:
        self._c[x] += 1
        self._max_element = max(self._max_element, x)

    def max(self) -> Any:
        return self._max_element


_trial_rng: ContextVar[Any] = ContextVar("trial_rng", default=random)


def get_rng(seed: Any = None) -> Any:
    """Resolve a seed into Python's module or a :class:`random.Random`."""

    if seed is None or seed is random or isinstance(seed, random.Random):
        return _trial_rng.get() if seed is None else seed
    return random.Random(seed)


class GumbelBatchedGenerator:
    """Non-numpy Gumbel number generator."""

    def __init__(self, seed: Any = None) -> None:
        self.rng = get_rng(seed)

    def __call__(self) -> Any:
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


def get_symbol_map(inputs: Any) -> dict[Any, str]:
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


def find_output_str(lhs: str) -> str:
    tmp_lhs = lhs.replace(",", "")
    return "".join(s for s in sorted(set(tmp_lhs)) if tmp_lhs.count(s) == 1)


def eq_to_inputs_output(eq: str) -> Any:
    lhs, *rhs = eq.split("->")
    inputs = tuple(map(tuple, lhs.split(",")))
    if rhs:
        output = tuple(rhs[0])
    else:
        output = tuple(find_output_str(lhs))
    return inputs, output


def inputs_output_to_eq(inputs: Any, output: Any, canonicalize: bool = False) -> str:
    if canonicalize:
        ind_map: dict[Any, str] = collections.defaultdict(
            map(get_symbol, itertools.count()).__next__
        )
        inputs = (map(ind_map.__getitem__, term) for term in inputs)
        output = tuple(map(ind_map.__getitem__, output))

    return f"{','.join(map(''.join, inputs))}->{''.join(output)}"


__all__ = [
    "DiskDict",
    "BitSet",
    "BitMembers",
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


def find_output_from_inputs(inputs: Any) -> tuple[Any, ...]:
    """Find the output indices for a given set of inputs. The outputs are
    calculated as the set of indices that appear only once, in the order they
    appear in the inputs. This is different to `einsum` where they in sorted
    order since we only require the indices to be hashable.

    Parameters
    ----------
    inputs : Sequence[Sequence[Hashable]]
        The input terms.

    Returns
    -------
    output : tuple[Hashable]
    """
    # need to compute output
    appeared = set()
    once: dict[Any, None] = {}
    for term in inputs:
        for ind in term:
            if ind in appeared:
                # appeared more than once
                once.pop(ind, None)
            else:
                # first appearance
                once[ind] = None
                appeared.add(ind)

    # dict insertion order is same as appearance order
    return tuple(once)


def is_edge_path(optimize: Any) -> Any:
    """Check if the optimize path is a list of indices or a single string."""
    return (
        isinstance(optimize, (list, tuple))
        and optimize
        and isinstance(optimize[0], (int, str))
    )


def canonicalize_inputs(
    inputs: Any,
    output: Any = None,
    shapes: Any = None,
    size_dict: Any = None,
    optimize: Any = None,
) -> Any:
    """Return a canonicalized version of the inputs and output, with the
    indices labelled from 'a', 'b', 'c', ... according to the order they appear
    in the equation.

    If ``output`` is not provided, it will be computed as the set of indices
    that appear once, in the order they appear on the inputs (note that this is
    different to `einsum` where they in sorted order since we only require the
    indices to be hashable and not comparable).

    If either ``shapes`` or ``size_dict`` is provided, then also compute the
    corresponding canonicalized ``size_dict`` for new index labels.

    Parameters
    ----------
    inputs : Sequence[Sequence[Hashable]]
        The input terms.
    output : Sequence[Hashable], optional
        The output term. If not supplied it will be computed.
    shapes : None or Sequence[tuple[int]], optional
        The shapes of each input.
    size_dict : None or dict[Hashable, int], optional
        The index size dictionary.

    Returns
    -------
    new_inputs : tuple[tuple[str]]
        The canonicalized input terms.
    new_output : tuple[str]
        The canonicalized output term.
    new_size_dict : dict[str, int] or None
        The canonicalized index size dictionary, ``None`` if ``size_dict`` or
        ``shapes`` was not provided.
    new_optimize : None or str or Sequence[str] or Sequence[int], optional
        The canonicalized optimize path, ``None`` if ``optimize`` was not
        provided.
    """

    if isinstance(optimize, str) and optimize in ("edgesort", "ncon"):
        # we'll need the new indices to have the same sorted order as
        # the supplied indices, not sorted by first appearance
        sorted_inds = sorted({ix for term in inputs for ix in term})
        ind_map: dict[Any, str] = {
            ix: get_symbol(i) for i, ix in enumerate(sorted_inds)
        }
    else:
        # we can just populate as the indices appear
        ind_map = collections.defaultdict(map(get_symbol, itertools.count()).__next__)

    new_inputs = tuple(tuple(ind_map[ind] for ind in term) for term in inputs)

    if output is not None:
        new_output = tuple(ind_map[ind] for ind in output)
    else:
        new_output = find_output_from_inputs(new_inputs)

    if size_dict is not None:
        new_size_dict = {ind_map[ind]: d for ind, d in size_dict.items()}
    elif shapes is not None:
        new_size_dict = shapes_inputs_to_size_dict(shapes, new_inputs)
    else:
        new_size_dict = None

    if optimize is not None:
        if is_edge_path(optimize):
            # edge path, need to update index names
            new_optimize = tuple(ind_map[ind] for ind in optimize)
        else:
            new_optimize = optimize
    else:
        new_optimize = None

    return new_inputs, new_output, new_size_dict, new_optimize


def convert_from_interleaved(args: Any) -> Any:
    """Convert from interleaved format ``array0, input0, array1, input1, ...``
    to a single equation and list of arrays. The arrays can just be shapes.
    """
    nargs = len(args)
    arrays = []
    inputs = []
    for i in range(nargs // 2):
        arrays.append(args[2 * i])
        inputs.append(args[2 * i + 1])
    symbol_map = get_symbol_map(inputs)
    eq = ",".join("".join(symbol_map[ix] for ix in term) for term in inputs)
    if nargs % 2 == 1:
        # has output specified
        eq += f"->{''.join(symbol_map[ix] for ix in args[-1])}"
    return eq, arrays


def check_ellipsis(term: str) -> bool:
    """Check if a einsum term has exactly one ellipsis ('...') or else no
    dots at all.
    """
    num_dots = term.count(".")
    if num_dots == 0:
        # no dots, no ellipsis
        return False
    if num_dots == 3:
        has_ellipsis = "..." in term
        if has_ellipsis:
            # has 1 full ellipsis
            return True
        # has 3 dots but not consecutive
        raise ValueError(f"Term is invalid: {term!r}")
    else:
        # not 0 or 3 dots
        raise ValueError(f"Term is invalid: {term!r}")


@lru_cache(2**14)
def parse_equation_ellipses(eq: str, shapes: Any, tuples: bool = False) -> Any:
    """ """
    lhs, *rhs = eq.split("->")
    inputs = lhs.split(",")

    if len(inputs) != len(shapes):
        raise ValueError(
            f"Number of inputs ({len(inputs)}) does not "
            f"match number of shapes ({len(shapes)})."
        )

    if "." in lhs:
        # need to handle ellipsis expansions
        replacements = {}
        used: set[str] = set()
        for i, term in enumerate(inputs):
            used.update(term)
            if check_ellipsis(term):
                if len(shapes[i]) < len(term) - 3:
                    raise ValueError("Too few dimensions for ellipsis")
                # how many indices needed to be expanded on this term
                replacements[i] = len(shapes[i]) - (len(term) - 3)

        # how many indices we need to expand all the ellipses
        req_ellipsis_inds = max(replacements.values())
        # get symbols for ellipses
        c = 0
        ellipses_inds: list[str] = []
        while len(ellipses_inds) < req_ellipsis_inds:
            ix = get_symbol(c)
            if ix not in used:
                ellipses_inds.append(ix)
            c += 1

        # make replacements
        for i, ne in replacements.items():
            inputs[i] = inputs[i].replace(
                "...", "".join(ellipses_inds[req_ellipsis_inds - ne :])
            )

        # check for output
        out_ellipses_indices = "".join(ellipses_inds)
        if rhs:
            output = rhs[0]
            if check_ellipsis(output):
                output = output.replace("...", out_ellipses_indices)
        else:
            # ellipsis dimension have to be leftmost in output
            # so we cannot leave to the default sort order
            output = out_ellipses_indices + find_output_str(lhs)

    else:
        # no ellipsis, just check for output
        if rhs:
            output = rhs[0]
        else:
            output = find_output_str(lhs)

    if tuples:
        return tuple(map(tuple, inputs)), tuple(output)

    return ",".join(inputs), output


def parse_einsum_input(
    args: Any, shapes: Any = False, tuples: bool = False, constants: Any = None
) -> Any:
    """Reproduce einsum input parsing, which handles both interleaved input,
    ellipsis expansions, and output calculation. The main processing is cached.

    Parameters
    ----------
    args : tuple
        The arguments to ``einsum``.
    shapes : bool, optional
        Whether arrays are being supplied (``False``) or shapes (``True``).
    tuples : bool, optional
        Whether to return parsed indices as strings or tuples.
    """
    if not isinstance(args[0], str):
        # convert from interleaved
        eq, arrays = convert_from_interleaved(args)
    else:
        eq, *arrays = args

    eq = "".join(eq.split())
    # prepare shapes for caching
    if shapes:
        if constants is not None:
            # need to resolve constants arrays to their shape
            _shapes = tuple(
                getattr(s, "shape", ()) if i in constants else s
                for i, s in enumerate(arrays)
            )
        else:
            _shapes = arrays

        if not isinstance(next((d for s in _shapes for d in s), 1), int):
            # first check any dimension to see if python int
            _shapes = tuple(tuple(int(d) for d in s) for s in _shapes)
        elif not isinstance(_shapes[0], tuple):
            # then check if individual shapes not supplied as tuples
            _shapes = tuple(tuple(s) for s in _shapes)
        else:
            # otherwise just need to convert list to tuple
            _shapes = tuple(_shapes)
    else:
        _shapes = tuple(getattr(a, "shape", ()) for a in arrays)

    # handle ellipsis expansions and compute output
    inputs, output = parse_equation_ellipses(eq, _shapes, tuples=tuples)

    return (inputs, output, arrays)


def shapes_inputs_to_size_dict(shapes: Any, inputs: Any) -> dict[Any, int]:
    """Match each term to its shape and retain broadcast dimensions."""
    sizes: dict[Any, int] = {}
    for term, shape in zip(inputs, shapes, strict=True):
        for ix, d in zip(term, shape, strict=True):
            size = int(d)
            previous = sizes.get(ix, 1)
            if size != 1 and previous not in (1, size):
                raise ValueError(
                    f"Incompatible dimensions for {ix!r}: {previous} and {size}"
                )
            sizes[ix] = previous if size == 1 else size
    return sizes
