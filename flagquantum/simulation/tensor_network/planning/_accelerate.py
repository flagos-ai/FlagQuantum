"""Optional Rust planning kernels. Python retains labels and tensor ownership."""

from __future__ import annotations

import os
from collections.abc import Hashable, Mapping, Sequence
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

from .cost import DEFAULT_SECONDARY_WEIGHT

if TYPE_CHECKING:
    from .greedy import ContractionProcessor
    from .tree import ContractionTree


def _load() -> ModuleType | None:
    if os.environ.get("FLAGQUANTUM_TN_RUST") == "0":
        return None
    name = f"{__package__}._tn_rust"
    try:
        return import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        return None


kernels = _load()


def incidence(terms: Sequence[Sequence[int]]) -> list[list[int]]:
    """Invert first-seen dense labels, preserving duplicate incidences."""
    if kernels is None or not hasattr(kernels, "incidence"):
        raise NotImplementedError(
            "The accelerated hypergraph builder requires rebuilding with FQ_BUILD_TN_RUST=1"
        )
    rows: list[list[int]] = kernels.incidence(terms)
    return rows


def graph_edges(
    nodes: Mapping[int, Sequence[Hashable]],
) -> dict[Hashable, tuple[int, ...]]:
    labels: dict[Hashable, int] = {}
    ids = tuple(nodes)
    terms = [
        [labels.setdefault(ix, len(labels)) for ix in term] for term in nodes.values()
    ]
    return {
        ix: tuple(map(ids.__getitem__, row))
        for ix, row in zip(labels, incidence(terms), strict=True)
    }


def greedy_path(
    processor: ContractionProcessor, max_neighbors: int
) -> list[tuple[int, int]] | None:
    """Pass immutable, post-simplification metadata in SSA insertion order."""
    if kernels is None or len(processor.nodes) < 12 or type(max_neighbors) is not int:
        return None
    if any(type(dim) is not int or dim < 1 for dim in processor.sizes):
        return None
    try:
        result: list[tuple[int, int]] = kernels.greedy_path(
            [processor.nodes.get(i) for i in range(processor.ssa)],
            processor.sizes,
            processor.appearances,
            list(processor.edges),
            max_neighbors,
        )
        return result
    except OverflowError:
        return None


def distances(
    ids: list[int], edges: Sequence[Sequence[int]], targets: set[int]
) -> dict[tuple[int, int], int] | None:
    if kernels is None or len(targets) < 8 or any(type(n) is not int for n in ids):
        return None
    positions = {node: i for i, node in enumerate(ids)}
    if not targets.issubset(positions):
        return None
    try:
        rows = kernels.distances(
            [[positions[node] for node in edge] for edge in edges],
            ids,
            [positions[node] for node in targets],
        )
    except OverflowError:
        return None
    if rows is None:
        return None
    return {(left, right): distance for left, right, distance in rows}


def slice_default(
    tree: ContractionTree,
    dims: Mapping[int, int],
    output: Sequence[int],
    peak: int,
    slices: int,
    minimize: str,
) -> bool:
    """Apply a completed zero-temperature search, or leave the tree unchanged."""
    if kernels is None or len(tree.inputs) < 12:
        return False
    if minimize == "flops":
        weights = (1.0, DEFAULT_SECONDARY_WEIGHT)
    elif minimize in ("write", "size"):
        weights = (DEFAULT_SECONDARY_WEIGHT, 1.0)
    else:
        return False
    labels = list(dims)
    positions = {label: i for i, label in enumerate(labels)}
    blocked = set(output)
    rows = [
        ([positions[x] for x in involved], [positions[x] for x in legs], size, flops)
        for involved, legs, size, flops in tree.contraction_cost_rows()
    ]
    try:
        result = kernels.slice_indices(
            rows,
            list(dims.values()),
            [x in blocked for x in labels],
            peak,
            slices,
            weights,
        )
    except OverflowError:
        return False
    if result is None:
        return False
    for ix in frozenset(labels[i] for i in result):
        tree.remove_ind_(ix)
    return True
