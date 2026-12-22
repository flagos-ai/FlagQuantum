"""Estimate and schedule contractions with shared intermediate results.

Derived from ``cotengra/core_multi.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from typing import Any

from .multi_cost import MultiObjectiveDense
from .tree import ContractionTree
from .tree_meta import SliceInfo, cached_node_property


class ContractionTreeMulti(ContractionTree):
    """Cost model and execution schedule for selected index configurations."""

    def __init__(
        self,
        inputs: Any,
        output: Any,
        size_dict: Any,
        sliced_inds: Any = (),
        objective: Any = None,
        track_cache: bool = False,
        **kwargs: Any,
    ) -> None:
        labels = tuple(dict.fromkeys(sliced_inds))
        if objective is None:
            objective = MultiObjectiveDense(math.prod(size_dict[ix] for ix in labels))
        super().__init__(inputs, output, size_dict, objective=objective, **kwargs)
        self.sliced_inds = {
            ix: SliceInfo(ix not in output, ix, size_dict[ix], None) for ix in labels
        }
        self.sliced_inputs = frozenset(
            i
            for i, term in enumerate(inputs)
            if any(ix in self.sliced_inds for ix in term)
        )
        self._track_cache = track_cache
        self._cache_est: float = 0

    def _remove_node(self, node: Any) -> None:
        if self._track_cache and not self.is_leaf(node):
            self._cache_est -= self.get_cache_contrib(node)
        super()._remove_node(node)

    def _update_tracked(self, node: Any) -> None:
        if self._track_cache and not self.is_leaf(node):
            self._cache_est += self.get_cache_contrib(node)
        super()._update_tracked(node)

    def set_state_from(self, other: Any) -> None:
        super().set_state_from(other)
        self._track_cache = other._track_cache
        self._cache_est = other._cache_est

    def set_default_objective(self, objective: Any) -> None:
        super().set_default_objective(objective)
        self._track_flops = False
        self._track_cache = False
        for info in self.info.values():
            info.pop("node_mult", None)
            info.pop("cache_contrib", None)

    @cached_node_property("node_var_inds")
    def get_node_var_inds(self, node: Any) -> dict[Any, None]:
        """Get the set of variable indices that a node depends on."""
        if self.N == 1 or self.is_leaf(node):
            i = 0 if self.N == 1 else self.node_to_input(node)
            term = self.inputs[i]
            return {ix: None for ix in term if ix in self.sliced_inds}

        try:
            left, r = self.children[node]
            return self.get_node_var_inds(left) | self.get_node_var_inds(r)
        except KeyError:
            return {
                ix: None
                for i in self.get_subgraph(node)
                for term in (self.inputs[i],)
                for ix in term
                if ix in self.sliced_inds
            }

    @cached_node_property("node_is_bright")
    def get_node_is_bright(self, node: Any) -> bool:
        """Get whether a node is 'bright', i.e. contains a different set of
        variable indices to either of its children, if a node is not bright
        then its children never have to be stored in the cache.
        """
        if self.N == 1 or self.is_leaf(node):
            i = 0 if self.N == 1 else self.node_to_input(node)
            term = self.inputs[i]
            return any(ix in self.sliced_inds for ix in term)

        left, r = self.children[node]
        return (self.get_node_var_inds(node) != self.get_node_var_inds(left)) or (
            self.get_node_var_inds(node) != self.get_node_var_inds(r)
        )

    @cached_node_property("node_mult")
    def get_node_mult(self, node: Any) -> Any:
        """Get the estimated 'multiplicity' of a node, i.e. the number of times
        it will have to be recomputed for different index configurations.
        """
        return self.get_default_objective().estimate_node_mult(self, node)

    def get_node_cache_mult(self, node: Any, sliced_ind_ordering: Any) -> Any:
        """Get the estimated 'cache multiplicity' of a node, i.e. the total
        number of versions with different index configurations that must be
        stored simultaneously in the cache.
        """
        return self.get_default_objective().estimate_node_cache_mult(
            self, node, sliced_ind_ordering
        )

    def get_flops(self, node: Any) -> Any:
        """The estimated total cost of computing a node for all index
        configurations.
        """
        return super().get_flops(node) * self.get_node_mult(node)

    @cached_node_property("cache_contrib")
    def get_cache_contrib(self, node: Any) -> Any:
        left, r = self.children[node]
        lr_peak = 0
        if self.get_node_is_bright(left):
            lr_peak += self.get_size(left)
        if self.get_node_is_bright(r):
            lr_peak += self.get_size(r) * self.get_node_mult(r)

        rl_peak = 0
        if self.get_node_is_bright(r):
            rl_peak += self.get_size(r)
        if self.get_node_is_bright(left):
            rl_peak += self.get_size(left) * self.get_node_mult(left)

        if lr_peak < rl_peak:
            return lr_peak
        self.children[node] = (r, left)
        self.contraction_cores.clear()
        for name in ("einsum_eq", "tensordot_axes", "tensordot_perm"):
            self.info[node].pop(name, None)
        return rl_peak

    def peak_size(self, order: Any = None, log: Any = None) -> Any:
        if isinstance(order, (int, float)) and log is None:
            log, order = order, None
        self._cache_est = sum(
            self.get_cache_contrib(node) for node, _, _ in self.traverse(order)
        )
        self._track_cache = True
        peak: Any = self._cache_est

        if log is not None:
            peak = math.log(peak, log)

        return peak

    def reorder_contractions_for_peak_est(self) -> bool:
        """Reorder the contractions to try and reduce the peak memory usage."""
        swapped = False

        for p, left, r in self.descend():
            lr_peak = 0
            if self.get_node_is_bright(left):
                lr_peak += self.get_size(left)
            if self.get_node_is_bright(r):
                lr_peak += self.get_size(r) * self.get_node_mult(r)

            rl_peak = 0
            if self.get_node_is_bright(r):
                rl_peak += self.get_size(r)
            if self.get_node_is_bright(left):
                rl_peak += self.get_size(left) * self.get_node_mult(left)

            if rl_peak < lr_peak:
                self.children[p] = (r, left)
                swapped = True

        if swapped:
            self.reset_contraction_indices()
        return swapped

    def reorder_sliced_inds(self) -> None:
        """Group variables by first use during traversal."""
        sliced_ind_ordering: dict[Any, None] = {}

        for node, _, _ in self.traverse():
            sliced_ind_ordering.update(self.get_node_var_inds(node))

        sliced_ind_ordering.update(dict.fromkeys(self.sliced_inds))
        self.sliced_inds = {ix: self.sliced_inds[ix] for ix in sliced_ind_ordering}

    def _schedule(self, configs: Any) -> Iterator[Any]:
        """Identify first computations and last consumers with full keys."""
        traversal = tuple(self.traverse())
        seen = set()
        uses: Counter[Any] = Counter()
        steps: list[tuple[Any, tuple[Any, ...], dict[Any, int]]] = []
        for supplied in configs:
            config = {ix: supplied[ix] for ix in self.sliced_inds}
            for ix, info in self.sliced_inds.items():
                if not 0 <= config[ix] < info.size:
                    raise IndexError(f"Invalid configuration for {ix!r}")

            def key(node: Any, values: Any = config) -> Any:
                return node, tuple(values[ix] for ix in self.get_node_var_inds(node))

            for parent, left, right in traversal:
                pkey = key(parent)
                if pkey not in seen:
                    seen.add(pkey)
                    children = (key(left), key(right))
                    uses.update(children)
                    steps.append((pkey, children, config))
            root = key(self.input_to_node(0) if self.N == 1 else self.root)
            uses[root] += 1
            steps.append((root, (), config))
        for target, sources, config in steps:
            release = []
            for k in sources or (target,):
                uses[k] -= 1
                if uses[k] == 0:
                    release.append(k)
            yield target, sources, release, config

    def exact_multi_stats(self, configs: Any) -> dict[str, Any]:
        """Count each distinct node configuration once, excluding input storage."""
        flops = write = peak = current = 0
        for (node, _), sources, release, _config in self._schedule(configs):
            if sources:
                flops += super().get_flops(node)
                size = self.get_size(node)
                current += size
                write += size
                peak = max(peak, current)
            for child, _ in release:
                if not self.is_leaf(child):
                    current -= self.get_size(child)
        return dict(flops=flops, write=write, size=self.max_size(), peak=peak)

    def contract_configs(
        self, arrays: Any, configs: Any, *, backend: Any = None
    ) -> Iterator[Any]:
        """Yield one result per configuration, sharing common subtrees."""
        from ..multi_execution import execute_configs

        return execute_configs(self, arrays, self._schedule(configs), backend=backend)

    def contract(self, arrays: Any, *args: Any, **kwargs: Any) -> Any:
        """Contract the whole equation using this path and normal slice accounting."""
        exact = ContractionTree.from_path(
            self.inputs, self.output, self.size_dict, path=self.get_path()
        )
        for ix in self.sliced_inds:
            exact.remove_ind_(ix)
        return exact.contract(arrays, *args, **kwargs)
