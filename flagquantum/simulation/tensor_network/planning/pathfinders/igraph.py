"""Optional igraph partitioning and dendrogram search.

Derived from ``cotengra/pathfinders/path_igraph.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from ..hypergraph import calc_edge_weight_float, calc_node_weight_float
from ..partition import PartitionTreeBuilder, jitter_dict
from ..registry import register_hyper_function
from ..tree import ContractionTree
from ..utils import get_rng


def oe_to_igraph(
    inputs: Any,
    output: Any,
    size_dict: Any,
    weight_nodes: str = "const",
    weight_edges: str = "log",
) -> Any:
    """Convert opt_einsum format to igraph graph incl. weights."""
    import igraph as ig

    graph = ig.Graph()
    node_weight: Callable[..., float] = calc_node_weight_float
    edge_weight: Callable[..., float] = calc_edge_weight_float

    # which positions each edge links
    ind2terms: dict[Any, list[str]] = defaultdict(list)
    for i, term in enumerate(inputs):
        nweight = node_weight(term, size_dict, weight_nodes)
        graph.add_vertex(str(i), weight=nweight)
        for ix in term:
            if ix not in output:
                ind2terms[ix].append(str(i))

    for ix, enodes in ind2terms.items():
        if len(enodes) != 2:
            continue

        eweight = edge_weight(ix, size_dict, weight_edges)
        graph.add_edge(*enodes, ind=ix, weight=eweight)

    return graph


def igraph_subgraph_find_membership(
    inputs: Any,
    output: Any,
    size_dict: Any,
    weight_nodes: str = "const",
    weight_edges: str = "log",
    method: str = "spinglass",
    parts: int = 2,
    seed: Any = None,
    **igraph_opts: Any,
) -> list[int]:
    graph = oe_to_igraph(inputs, output, size_dict, weight_nodes, weight_edges)

    # first check for disconnected components
    components = graph.components()
    if len(components) > 1:
        return list(components.membership)

    weight_lbl = "weight" if weight_edges != "const" else None
    nd_weight_lbl = "weight" if weight_nodes != "const" else None

    if method == "spinglass":
        igraph_opts.setdefault("spins", parts)
        clustering = graph.community_spinglass(weight_lbl, **igraph_opts)

    elif method == "infomap":
        clustering = graph.community_infomap(weight_lbl, nd_weight_lbl, **igraph_opts)

    elif method == "label_propagation":
        rng = get_rng(seed)

        initial = [rng.choice(range(parts)) for _ in range(len(graph.vs))]
        clustering = graph.community_label_propagation(
            weight_lbl, initial=initial, **igraph_opts
        )

    elif method == "multilevel":
        clustering = graph.community_multilevel(weight_lbl, **igraph_opts)

    elif method == "leading_eigenvector":
        igraph_opts.setdefault("clusters", parts)
        clustering = graph.community_leading_eigenvector(
            weights=weight_lbl, **igraph_opts
        )

    else:
        raise ValueError(f"Unknown community method {method!r}")
    return list(clustering.membership)


igraph_to_tree = PartitionTreeBuilder(igraph_subgraph_find_membership)
trial_igraph_partition = igraph_to_tree.trial_fn


def trial_igraph_dendrogram(
    inputs: Any,
    output: Any,
    size_dict: Any,
    weight_nodes: str = "const",
    weight_edges: str = "log",
    random_strength: float = 0.1,
    method: str = "betweenness",
    **kwargs: Any,
) -> ContractionTree:
    """A single, repeatable, igraph trial run. This is for igraph methods that
    naturally produce a dendrogram (== ssa_path).
    """
    graph = oe_to_igraph(
        inputs,
        output,
        size_dict=jitter_dict(size_dict, random_strength),
        weight_nodes=weight_nodes,
        weight_edges=weight_edges,
    )

    if weight_edges != "const":
        kwargs.setdefault("weights", "weight")

    if method == "betweenness":
        kwargs.setdefault("clusters", 2)
        kwargs.setdefault("directed", False)
        dendrogram = graph.community_edge_betweenness(**kwargs)

    elif method == "walktrap":
        kwargs.setdefault("steps", 100)
        dendrogram = graph.community_walktrap(**kwargs)

    elif method == "fastgreedy":
        dendrogram = graph.community_fastgreedy(**kwargs)

    else:
        raise ValueError("Invalid method: '{}'.".format(method))

    ssa_path = dendrogram.merges
    from_path: Callable[..., ContractionTree] = ContractionTree.from_path
    return from_path(inputs, output, size_dict, ssa_path=ssa_path, autocomplete=True)


# ----------------------------- HYPER REGISTERS ----------------------------- #


register_hyper_function(
    name="walktrap",
    ssa_func=functools.partial(trial_igraph_dendrogram, method="walktrap"),
    space={
        "random_strength": {"type": "FLOAT_EXP", "min": 0.01, "max": 10.0},
        "steps": {"type": "INT", "min": 4, "max": 200},
    },
)

register_hyper_function(
    name="betweenness",
    ssa_func=functools.partial(trial_igraph_dendrogram, method="betweenness"),
    space={
        "random_strength": {"type": "FLOAT_EXP", "min": 0.01, "max": 10.0},
    },
)


def trial_spinglass(
    inputs: Any,
    output: Any,
    size_dict: Any,
    icool_fact: float = 0.01,
    igamma: float = 0.01,
    **kwargs: Any,
) -> ContractionTree:
    return trial_igraph_partition(
        inputs,
        output,
        size_dict,
        method="spinglass",
        gamma=(1 - igamma),
        cool_fact=(1 - icool_fact),
        **kwargs,
    )


register_hyper_function(
    name="spinglass",
    ssa_func=trial_spinglass,
    space={
        "random_strength": {"type": "FLOAT_EXP", "min": 0.001, "max": 1.0},
        "weight_edges": {"type": "STRING", "options": ["const", "log"]},
        "start_temp": {"type": "FLOAT_EXP", "min": 0.5, "max": 5.0},
        "stop_temp": {"type": "FLOAT_EXP", "min": 0.001, "max": 0.2},
        "icool_fact": {"type": "FLOAT_EXP", "min": 0.001, "max": 0.05},
        "update_rule": {"type": "STRING", "options": ["config", "simple"]},
        "igamma": {"type": "FLOAT_EXP", "min": 0.001, "max": 0.1},
        "cutoff": {"type": "INT", "min": 10, "max": 40},
        "parts": {"type": "INT", "min": 2, "max": 16},
        "parts_decay": {"type": "FLOAT", "min": 0.0, "max": 1.0},
    },
)


register_hyper_function(
    name="labelprop",
    ssa_func=functools.partial(trial_igraph_partition, method="label_propagation"),
    space={
        "random_strength": {"type": "FLOAT_EXP", "min": 0.01, "max": 10.0},
        "weight_edges": {"type": "STRING", "options": ["const", "log"]},
        "cutoff": {"type": "INT", "min": 10, "max": 40},
        "parts": {"type": "INT", "min": 2, "max": 16},
        "parts_decay": {"type": "FLOAT", "min": 0.0, "max": 1.0},
    },
)
