"""Compatibility hashes for contraction geometry and search options.

Derived from ``cotengra/reusable.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

# SHA-1 identifies upstream cache entries and never authenticates data.
# Use pickle only to produce upstream-compatible bytes. Cache records are
# always JSON and never decoded with pickle.
import collections
import hashlib
import pickle
from typing import Any


def sortedtuple(x: Any) -> tuple[Any, ...]:
    return tuple(sorted(x))


def make_hashable(x: Any) -> Any:
    """Make ``x`` hashable by recursively turning list into tuples and dicts
    into sorted tuples of key-value pairs.
    """
    if isinstance(x, list):
        return tuple(map(make_hashable, x))
    if isinstance(x, dict):
        return tuple(sorted((k, make_hashable(v)) for k, v in x.items()))
    return x


def hash_contraction_a(inputs: Any, output: Any, size_dict: Any) -> str:
    if not isinstance(next(iter(size_dict.values()), 1), int):
        # hashing e.g. numpy int won't match!
        size_dict = {k: int(v) for k, v in size_dict.items()}

    return hashlib.sha1(
        pickle.dumps(
            (
                tuple(map(sortedtuple, inputs)),
                sortedtuple(output),
                sortedtuple(size_dict.items()),
            )
        ),
        usedforsecurity=False,
    ).hexdigest()


def hash_contraction_b(inputs: Any, output: Any, size_dict: Any) -> str:
    # label each index as the sorted tuple of nodes it is incident to
    edges: dict[Any, list[int]] = collections.defaultdict(list)
    for ix in output:
        edges[ix].append(-1)
    for i, term in enumerate(inputs):
        for ix in term:
            edges[ix].append(i)

    # then sort edges by each's incidence nodes
    canonical_edges = sortedtuple(map(sortedtuple, edges.values()))

    return hashlib.sha1(
        pickle.dumps((canonical_edges, sortedtuple(size_dict.items()))),
        usedforsecurity=False,
    ).hexdigest()


def hash_contraction(
    inputs: Any, output: Any, size_dict: Any, method: str = "a"
) -> str:
    """Compute a hash for a particular contraction geometry."""
    if method == "a":
        return hash_contraction_a(inputs, output, size_dict)
    if method == "b":
        return hash_contraction_b(inputs, output, size_dict)
    raise ValueError("Unknown hash method: {}".format(method))


def options_hash(options: dict[str, Any], defaults: tuple[tuple[str, Any], ...]) -> str:
    key = tuple((k, make_hashable(options.get(k, v))) for k, v in defaults)
    return hashlib.sha1(pickle.dumps(key), usedforsecurity=False).hexdigest()
