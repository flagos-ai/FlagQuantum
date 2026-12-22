"""Build trees by recursive division or agglomeration.

Derived from ``cotengra/core.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning types, dispatch and partition progress guards.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import collections
import random
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any

from .tree import ContractionTree
from .utils import get_rng


def jitter(x: int | float, strength: float, rng: Any) -> float:
    return float(x * (1 + strength * rng.expovariate(1.0)))


def jitter_dict(
    size_dict: Mapping[Hashable, int | float],
    strength: float,
    seed: int | random.Random | None = None,
) -> dict[Hashable, float]:
    rng = get_rng(seed)
    return {label: jitter(size, strength, rng) for label, size in size_dict.items()}


class PartitionTreeBuilder:
    """Function wrapper that takes a function that partitions graphs and
    uses it to build a contraction tree. ``partition_fn`` should have
    signature:

        def partition_fn(inputs, output, size_dict,
                         weight_nodes, weight_edges, **kwargs):
            ...
            return membership

    Where ``weight_nodes`` and ``weight_edges`` describe how to weight the
    nodes and edges of the graph respectively and ``membership`` should be a
    list of integers of length ``len(inputs)`` labelling which partition
    each input node should be put it.
    """

    def __init__(self, partition_fn: Callable[..., Sequence[int]]) -> None:
        self.partition_fn = partition_fn

    def build_divide(
        self,
        inputs: Any,
        output: Any,
        size_dict: Any,
        random_strength: float = 0.01,
        cutoff: int = 10,
        parts: int = 2,
        parts_decay: float = 0.5,
        sub_optimize: Any = "greedy",
        super_optimize: Any = "random-greedy-128",
        check: bool = False,
        seed: Any = None,
        **partition_opts: Any,
    ) -> ContractionTree:
        factory: Callable[..., ContractionTree] = ContractionTree
        result = factory(
            inputs,
            output,
            size_dict,
            track_childless=True,
        )
        tree: Any = result

        rng = get_rng(seed)
        rand_size_dict = jitter_dict(size_dict, random_strength, rng)

        dynamic_imbalance = ("imbalance" in partition_opts) and (
            "imbalance_decay" in partition_opts
        )
        if dynamic_imbalance:
            imbalance = partition_opts.pop("imbalance")
            imbalance_decay = partition_opts.pop("imbalance_decay")
        else:
            imbalance = imbalance_decay = 0.0

        dynamic_fix = partition_opts.get("fix_output_nodes", None) == "auto"

        while tree.childless:
            top_node = next(iter(tree.childless))
            subgraph = tree.get_subgraph(top_node)
            subsize = len(subgraph)

            # skip straight to better method
            if subsize <= cutoff:
                tree.contract_nodes(
                    [tree.input_to_node(x) for x in subgraph],
                    grandparent=top_node,
                    optimize=sub_optimize,
                    check=check,
                )
                continue

            # relative subgraph size
            s = subsize / tree.N

            # let the target number of communities depend on subgraph size
            parts_s = max(int(s**parts_decay * parts), 2)

            # let the imbalance either rise or fall
            if dynamic_imbalance:
                if imbalance_decay >= 0:
                    imbalance_s = s**imbalance_decay * imbalance
                else:
                    imbalance_s = 1 - s**-imbalance_decay * (1 - imbalance)
                partition_opts["imbalance"] = imbalance_s

            if dynamic_fix:
                # for the top level subtree (s==1.0) we partition the outputs
                # nodes first into their own bi-partition
                parts_s = 2
                partition_opts["fix_output_nodes"] = s == 1.0

            # partition! get community membership list e.g.
            # [0, 0, 1, 0, 1, 0, 0, 2, 2, ...]
            inputs = tuple(map(tuple, tree.node_to_terms(top_node)))
            output = tuple(tree.get_legs(top_node))
            membership = self.partition_fn(
                inputs,
                output,
                rand_size_dict,
                parts=parts_s,
                seed=rng,
                **partition_opts,
            )

            # divide subgraph up e.g. if we enumerate the subgraph index sets
            # (0, 1, 2, 3, 4, 5, 6, 7, 8, ...) ->
            # ({0, 1, 3, 5, 6}, {2, 4}, {7, 8})
            partitions = separate(subgraph, membership)

            if len(partitions) == 1:
                # no communities found - contract all remaining leaves
                tree.contract_nodes(
                    tuple(map(tree.input_to_node, subgraph)),
                    grandparent=top_node,
                    optimize=sub_optimize,
                    check=check,
                )
                continue

            tree.contract_nodes(
                partitions,
                grandparent=top_node,
                optimize=super_optimize,
                check=check,
            )

        if check:
            assert tree.is_complete()

        return result

    def build_agglom(
        self,
        inputs: Any,
        output: Any,
        size_dict: Any,
        random_strength: float = 0.01,
        groupsize: int = 4,
        sub_optimize: Any = "greedy",
        check: bool = False,
        seed: Any = None,
        **partition_opts: Any,
    ) -> ContractionTree:
        factory: Callable[..., ContractionTree] = ContractionTree
        result = factory(
            inputs,
            output,
            size_dict,
            track_childless=True,
        )
        tree: Any = result
        if groupsize < 2:
            raise ValueError("groupsize must be at least 2")
        rng = get_rng(seed)
        rand_size_dict = jitter_dict(size_dict, random_strength, rng)
        leaves = list(tree.gen_leaves())
        output = tuple(tree.output)

        while len(leaves) > groupsize:
            # choose number of partitions so that each
            # has approximately ``groupsize`` nodes
            parts = max(2, len(leaves) // groupsize)

            # partition! get community membership list
            inputs = [tuple(tree.get_legs(node)) for node in leaves]
            membership = self.partition_fn(
                inputs,
                output,
                rand_size_dict,
                parts=parts,
                seed=rng,
                **partition_opts,
            )

            # group leaves according to partition label
            partitions = separate(leaves, membership)

            if len(partitions) in (1, len(leaves)):
                # No further reduction possible, move to final contraction
                break

            # contract each group into a new leaf
            leaves = [
                tree.contract_nodes(
                    partition,
                    check=check,
                    optimize=sub_optimize,
                )
                for partition in partitions
            ]

        if len(leaves) > 1:
            # contract any remaining leaves together
            tree.contract_nodes(
                leaves,
                check=check,
                optimize=sub_optimize,
                grandparent=tree.root,
            )

        if check:
            assert tree.is_complete()

        return result

    def trial_fn(
        self, inputs: Any, output: Any, size_dict: Any, **partition_opts: Any
    ) -> ContractionTree:
        return self.build_divide(inputs, output, size_dict, **partition_opts)

    def trial_fn_agglom(
        self, inputs: Any, output: Any, size_dict: Any, **partition_opts: Any
    ) -> ContractionTree:
        return self.build_agglom(inputs, output, size_dict, **partition_opts)


def separate(xs: Sequence[Any], blocks: Sequence[int]) -> list[list[Any]]:
    """Group nodes in label order and preserve order within each group."""
    groups: dict[int, list[Any]] = collections.defaultdict(list)
    for node, label in zip(xs, blocks, strict=True):
        groups[label].append(node)
    return [groups[label] for label in sorted(groups)]
