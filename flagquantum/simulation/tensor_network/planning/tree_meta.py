"""Tree metadata and leg utilities compatible with cotengra 0.8.3.

Derived from ``cotengra/core.py`` in cotengra 0.8.3, Copyright
(c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: separate construction, node accounting, path ordering and
refinement into native planning modules.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar


@dataclass(frozen=True, eq=False)
class TreeStats(Mapping[str, int]):
    """Immutable statistics with attribute and mapping access."""

    flops: int
    write: int
    size: int

    def __getitem__(self, key: str) -> int:
        if key == "flops":
            return self.flops
        if key == "write":
            return self.write
        if key == "size":
            return self.size
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(("flops", "write", "size"))

    def __len__(self) -> int:
        return 3

    def __hash__(self) -> int:
        return hash((self.flops, self.write, self.size))


Result = TypeVar("Result")


def cached_node_property(
    name: str,
) -> Callable[[Callable[[Any, Any], Result]], Callable[[Any, Any], Result]]:
    """Decorator for caching information about nodes."""

    def wrapper(meth: Callable[[Any, Any], Result]) -> Callable[[Any, Any], Result]:
        @functools.wraps(meth)
        def getter(self: Any, node: Any) -> Result:
            try:
                result: Result = self.info[node][name]
                return result
            except KeyError:
                self.info[node][name] = value = meth(self, node)
                return value

        return getter

    return wrapper


def legs_union(legs_seq: Iterable[dict[Any, int]]) -> dict[Any, int]:
    """Combine a sequence of legs into a single set of legs, summing their
    appearances.
    """
    new_legs, *rem_legs = legs_seq
    new_legs = new_legs.copy()
    for legs in rem_legs:
        for ix, ix_count in legs.items():
            new_legs[ix] = new_legs.get(ix, 0) + ix_count
    return new_legs


def legs_without(legs: dict[Any, int], ind: Any) -> dict[Any, int]:
    """Discard ``ind`` from legs to create a new set of legs."""
    new_legs = legs.copy()
    new_legs.pop(ind, None)
    return new_legs


def get_with_default(k: Any, obj: dict[Any, Any], default: Any) -> Any:
    return obj.get(k, default)


@dataclass(order=True, frozen=True)
class SliceInfo:
    inner: bool
    ind: str
    size: int
    project: int | None

    @property
    def sliced_range(self) -> Sequence[int]:
        if self.project is None:
            return range(self.size)
        return [self.project]


def get_slice_strides(sliced_inds: dict[Any, SliceInfo]) -> list[int]:
    """Compute the 'strides' given the (ordered) dictionary of sliced indices."""
    slice_infos = list(sliced_inds.values())
    nsliced = len(slice_infos)
    strides = [1] * nsliced
    # backwards cumulative product
    for i in range(nsliced - 2, -1, -1):
        strides[i] = strides[i + 1] * slice_infos[i + 1].size
    return strides


class TreeState(Protocol):
    """Local node, path and refinement methods share one tree instance.

    Node identifiers vary with the node backend. Labels are hashable and
    the dictionary at each node stores heterogeneous cached properties.
    """

    N: int
    root: Any
    inputs: Sequence[Sequence[Hashable]]
    output: Sequence[Hashable]
    size_dict: dict[Any, int]
    children: dict[Any, tuple[Any, ...]]
    info: dict[Any, dict[str, Any]]
    appearances: dict[Any, int]
    nodeops: Any
    preprocessing: dict[Any, Any]
    contraction_cores: dict[Any, Any]
    multiplicity: int
    sliced_inds: dict[Any, SliceInfo]
    sliced_inputs: frozenset[int]
    already_optimized: dict[Any, Any]
    _flops: int
    _write: int
    _sizes: Any
    _track_flops: bool
    _track_size: bool
    _track_write: bool

    @property
    def nslices(self) -> int: ...
    def _remove_node(self, *args: Any, **kwargs: Any) -> Any: ...
    def _subtree_reconfigure_descend(self, *args: Any, **kwargs: Any) -> Any: ...
    def _subtree_reconfigure_rand_select(self, *args: Any, **kwargs: Any) -> Any: ...
    def _subtree_remove_and_optimize(self, *args: Any, **kwargs: Any) -> Any: ...
    def calc_subtree_candidates(self, *args: Any, **kwargs: Any) -> Any: ...
    def combo_cost(self, *args: Any, **kwargs: Any) -> Any: ...
    def compute_centralities(self, *args: Any, **kwargs: Any) -> Any: ...
    def compute_leaf_legs(self, *args: Any, **kwargs: Any) -> Any: ...
    def contract_nodes(self, *args: Any, **kwargs: Any) -> Any: ...
    def contract_nodes_pair(self, *args: Any, **kwargs: Any) -> Any: ...
    def contract_stats(self, *args: Any, **kwargs: Any) -> TreeStats: ...
    def contraction_cost_rows(self) -> Any: ...
    def contraction_cost(self, *args: Any, **kwargs: Any) -> Any: ...
    def copy(self, *args: Any, **kwargs: Any) -> Any: ...
    def descend(self, *args: Any, **kwargs: Any) -> Any: ...
    def describe(self, *args: Any, **kwargs: Any) -> str | None: ...
    def gen_leaves(self, *args: Any, **kwargs: Any) -> Any: ...
    def get_can_dot(self, *args: Any, **kwargs: Any) -> Any: ...
    def get_centrality(self, *args: Any, **kwargs: Any) -> Any: ...
    def get_default_objective(self, *args: Any, **kwargs: Any) -> Any: ...
    def get_extent(self, *args: Any, **kwargs: Any) -> int: ...
    def get_flops(self, *args: Any, **kwargs: Any) -> int: ...
    def get_hypergraph(self, *args: Any, **kwargs: Any) -> Any: ...
    def get_inds(self, *args: Any, **kwargs: Any) -> Any: ...
    def get_involved(self, *args: Any, **kwargs: Any) -> Any: ...
    def get_legs(self, *args: Any, **kwargs: Any) -> Any: ...
    def get_path(self, *args: Any, **kwargs: Any) -> tuple[tuple[int, int], ...]: ...
    def get_peak_size(self, *args: Any, **kwargs: Any) -> Any: ...
    def get_size(self, *args: Any, **kwargs: Any) -> int: ...
    def get_ssa_path(
        self, *args: Any, **kwargs: Any
    ) -> tuple[tuple[int, int], ...]: ...
    def get_subgraph(self, node: Any) -> tuple[int, ...]: ...
    def get_subtree(self, *args: Any, **kwargs: Any) -> Any: ...
    def get_tensordot_perm(self, *args: Any, **kwargs: Any) -> Any: ...
    def has_preprocessing(self, *args: Any, **kwargs: Any) -> Any: ...
    def input_to_node(self, *args: Any, **kwargs: Any) -> Any: ...
    def is_complete(self, *args: Any, **kwargs: Any) -> bool: ...
    def is_leaf(self, *args: Any, **kwargs: Any) -> bool: ...
    def is_root(self, *args: Any, **kwargs: Any) -> Any: ...
    def max_size(self, *args: Any, **kwargs: Any) -> Any: ...
    def naive_cost(self, *args: Any, **kwargs: Any) -> Any: ...
    def node_to_terms(self, *args: Any, **kwargs: Any) -> Any: ...
    def peak_size(self, *args: Any, **kwargs: Any) -> Any: ...
    def remove_ind_(self, *args: Any, **kwargs: Any) -> Any: ...
    def reset_contraction_indices(self, *args: Any, **kwargs: Any) -> Any: ...
    def restore_ind(self, *args: Any, **kwargs: Any) -> Any: ...
    def restore_ind_(self, *args: Any, **kwargs: Any) -> Any: ...
    def slice_(self, *args: Any, **kwargs: Any) -> Any: ...
    def subtree_reconfigure_(self, *args: Any, **kwargs: Any) -> Any: ...
    def subtree_reconfigure_forest_(self, *args: Any, **kwargs: Any) -> Any: ...

    surface_order: Callable[..., Any]

    def total_flops(self, *args: Any, **kwargs: Any) -> Any: ...
    def total_write(self, *args: Any, **kwargs: Any) -> Any: ...
    def traverse(self, *args: Any, **kwargs: Any) -> Iterable[tuple[Any, Any, Any]]: ...
    def unslice_all_(self, *args: Any, **kwargs: Any) -> Any: ...
