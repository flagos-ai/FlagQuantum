# Copyright 2023 Google LLC
# Copyright Johnnie Gray and quimb contributors
# SPDX-License-Identifier: Apache-2.0
# Shape-only delegation follows Qualtran v0.7.0 _dense.py and Quimb 1.15.0
# TensorNetwork.contraction_width/contraction_tree, using FlagQuantum's native
# cotengra-compatible planning core.

"""Return the locked dense protocol's contraction width without numerical work."""

from collections.abc import Sequence
from math import isfinite
from numbers import Real

from .models import TensorNetworkNode
from .path_search import _label_dims
from .planning import ContractionTree, GreedyOptimizer
from .planning.utils import get_symbol

_GREEDY_OPTIMIZER = GreedyOptimizer(temperature=0.0, accel=False)


def _canonical_contraction(
    nodes: Sequence[TensorNetworkNode],
    dims: dict[int, int],
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...], dict[str, int]]:
    """Mirror cotengra 0.8.3's canonicalize_inputs for a shape-only problem."""

    counts: dict[int, int] = {}
    for node in nodes:
        for label in node.labels:
            counts[label] = counts.get(label, 0) + 1

    label_map = {
        label: get_symbol(index)
        for index, label in enumerate(dims)
    }
    inputs = tuple(
        tuple(label_map[label] for label in node.labels)
        for node in nodes
    )
    output = tuple(
        label_map[label]
        for label in dims
        if counts[label] == 1
    )
    size_dict = {
        label_map[label]: dimension
        for label, dimension in dims.items()
    }
    return inputs, output, size_dict


def tensor_contraction_width(nodes: Sequence[TensorNetworkNode]) -> float:
    """Return the locked-default greedy tree's reported width using native planning.

    Match cotengra 0.8.3's shape-only ``array_contract_tree(...,
    optimize="greedy")`` call, including first-appearance canonicalization and
    output inference. Single-leaf and two-leaf networks use those upstream
    trivial paths; larger networks use FlagQuantum's native pure-Python greedy
    planner. This is a planner tree statistic, not a memory-capacity guarantee
    or a measured RAM peak. Scalar, repeated-index and hyperedge handling remain
    with that same planner. No numerical arrays or external trees cross this
    boundary.

    Cotengra0.8.3 returns raw size for a single leaf before applying log2; that
    historical behavior is preserved and tested rather than silently changing the
    simplification trigger. Multi-leaf width uses log2(maximum produced size).

    This native path does not import or require cotengra. Meta tensors are
    supported. Empty networks, inconsistent dimensions and non-positive extents
    are refused; an invalid planner result raises ValueError. Upstream
    process/thread strategy overrides are not mirrored: this helper implements
    the pinned default strategy, explicitly greedy.
    """
    if not nodes:
        raise ValueError("contraction width requires at least one tensor node")
    dims = _label_dims(nodes)
    if any(size < 1 for size in dims.values()):
        raise ValueError("contraction width requires positive index dimensions")

    inputs, output, size_dict = _canonical_contraction(nodes, dims)
    if len(inputs) == 1:
        tree = ContractionTree.from_path(
            inputs,
            output,
            size_dict,
            path=(),
        )
    elif len(inputs) == 2:
        tree = ContractionTree.from_path(
            inputs,
            output,
            size_dict,
            path=((0, 1),),
        )
    else:
        tree = _GREEDY_OPTIMIZER.search(inputs, output, size_dict)

    width = tree.contraction_width()
    if (
        isinstance(width, bool)
        or not isinstance(width, Real)
        or not isfinite(width)
        or width < 0
    ):
        raise ValueError("contraction planner must return a finite nonnegative width")
    return float(width)
