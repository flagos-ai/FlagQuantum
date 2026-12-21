"""Network layouts and contraction tree rendering.

Derived from ``cotengra/plot.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native plotting, modular layout and typing.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
import importlib.util
import math
from typing import Any

from .plot_styles import show_and_close, use_neutral_style


def tree_to_networkx(tree: Any) -> Any:
    import networkx as nx

    graph = nx.Graph()

    for c, (p, left, r) in enumerate(tree.traverse()):
        graph.add_edge(
            p,
            left,
            size=math.log10(tree.get_size(left) + 1) + 1,
            weight=tree.get_extent(left),
            contraction=c,
        )
        graph.add_edge(
            p,
            r,
            size=math.log10(tree.get_size(r) + 1) + 1,
            weight=tree.get_extent(r),
            contraction=c,
        )
        graph.nodes[p]["contraction"] = min(c, graph.nodes[p].get("contraction", c))
        graph.nodes[left]["contraction"] = min(
            c, graph.nodes[left].get("contraction", c)
        )
        graph.nodes[r]["contraction"] = min(c, graph.nodes[r].get("contraction", c))

    for node in tree.info:
        graph.nodes[node]["flops"] = math.log10(tree.get_flops(node) + 1) + 1

    return graph


def hypergraph_compute_plot_info_g(
    hypergraph: Any,
    graph: Any,
    highlight: Any = (),
    node_color: Any = (0.5, 0.5, 0.5, 1.0),
    edge_color: Any = (0.0, 0.0, 0.0),
    edge_alpha: Any = 1 / 3,
    colormap: Any = "Spectral_r",
    centrality: Any = False,
    sliced_inds: Any = (),
    edge_style: Any = "-",
    hyperedge_style: Any = "--",
    sliced_style: Any = ":",
) -> Any:
    """Imbue the networkx representation, ``G``, of hypergraph, ``H`` with
    relevant plot information as node and edge attributes.
    """
    import matplotlib as mpl
    import matplotlib.cm

    if edge_color is False:
        edge_color = (0.5, 0.5, 0.5)

    if edge_color is True:
        from .schematic import hash_to_color

        def _edge_colorer(ix: Any) -> Any:
            if ix in highlight:
                return (1.0, 0.0, 1.0, edge_alpha**0.5)
            return hash_to_color(ix)

    else:
        rgb = (*mpl.colors.to_rgb(edge_color), edge_alpha)

        def _edge_colorer(ix: Any) -> Any:
            if ix in highlight:
                return (1.0, 0.0, 1.0, edge_alpha**0.5)
            return rgb

    for *_, edata in graph.edges(data=True):
        ix = edata["ind"]
        width = math.log2(hypergraph.size_dict.get(ix, 2))
        color = _edge_colorer(ix)

        if edata["hyperedge"] or edata["output"]:
            label = ""
        else:
            label = f"{ix}"

        if ix in sliced_inds:
            style = sliced_style
        elif edata["hyperedge"]:
            style = hyperedge_style
        else:
            style = edge_style

        edata["color"] = color
        edata["width"] = width
        edata["label"] = label
        edata["style"] = style

        if "multi" in edata:
            multidata = edata["multi"]
            for ix in multidata["inds"]:
                multidata.setdefault("widths", []).append(
                    math.log2(hypergraph.size_dict.get(ix, 2))
                )
                multidata.setdefault("colors", []).append(_edge_colorer(ix))
                # multiedges can only be inner non-hyper indices
                multidata.setdefault("labels", []).append(f"{ix}")
                multidata.setdefault("styles", []).append(
                    sliced_style if ix in sliced_inds else edge_style
                )

    if centrality:
        if centrality == "resistance":
            color_values = hypergraph.resistance_centrality()
        elif centrality == "simple":
            color_values = hypergraph.simple_centrality()
        else:
            color_values = centrality

        if isinstance(colormap, mpl.colors.Colormap):
            cmap = colormap
        else:
            cmap = getattr(matplotlib.cm, colormap)

    if node_color is False:
        node_color = (0.5, 0.5, 0.5)

    if node_color is True:
        from .schematic import auto_colors

        node_colors = dict(
            zip(
                sorted(hypergraph.nodes),
                auto_colors(hypergraph.get_num_nodes()),
                strict=False,
            )
        )

        def _node_colorer(nd: Any) -> Any:
            return node_colors[nd]

    elif node_color == "centrality":

        def _node_colorer(nd: Any) -> Any:
            return cmap(color_values[nd])

    else:

        def _node_colorer(nd: Any) -> Any:
            return node_color

    for nd, ndata in graph.nodes(data=True):
        hyperedge = ndata["hyperedge"]
        output = ndata.get("output", False)

        if hyperedge or output:
            color = (0.0, 0.0, 0.0, 0.0)
            if hyperedge and output:
                label = ""
            else:
                label = f"{ndata['ind']}"
        else:
            color = _node_colorer(nd)
            label = f"{nd}"  # H.inputs[nd]

        ndata["color"] = color
        ndata["label"] = label


def rotate(xy: Any, theta: Any) -> Any:
    """Return a rotated set of points."""
    import numpy as np

    s = np.sin(theta)
    c = np.cos(theta)

    xyr = np.empty_like(xy)
    xyr[:, 0] = c * xy[:, 0] - s * xy[:, 1]
    xyr[:, 1] = s * xy[:, 0] + c * xy[:, 1]

    return xyr


def span(xy: Any) -> Any:
    """Return the vertical span of the points."""
    return xy[:, 1].max() - xy[:, 1].min()


def massage_pos(pos: Any, nangles: Any = 100, flatten: Any = False) -> Any:
    """Rotate a position dict's points to cover a small vertical span"""
    import numpy as np

    xy = np.empty((len(pos), 2))
    for i, (x, y) in enumerate(pos.values()):
        xy[i, 0] = x
        xy[i, 1] = y

    thetas = np.linspace(0, 2 * np.pi, nangles, endpoint=False)
    rxys = (rotate(xy, theta) for theta in thetas)
    rxy0 = min(rxys, key=span)

    if flatten:
        rxy0[:, 1] /= 2

    return dict(zip(pos, rxy0, strict=False))


def layout_pygraphviz(
    graph: Any,
    prog: Any = "neato",
    dim: Any = 2,
    **kwargs: Any,
) -> Any:
    # TODO: fix nodes with pin attribute
    # TODO: initial positions
    # TODO: max iters
    # TODO: spring parameter
    import pygraphviz as pgv

    agraph = pgv.AGraph()
    mapping = {}
    for nodea, nodeb in graph.edges():
        s_nodea = str(nodea)
        s_nodeb = str(nodeb)
        mapping[s_nodea] = nodea
        mapping[s_nodeb] = nodeb
        agraph.add_edge(s_nodea, s_nodeb)

    kwargs = {}

    if dim == 2.5:
        kwargs["dim"] = 3
        kwargs["dimen"] = 2
    else:
        kwargs["dim"] = kwargs["dimen"] = dim
    args = " ".join(f"-G{k}={v}" for k, v in kwargs.items())

    # run layout algorithm
    agraph.layout(prog=prog, args=args)

    # extract layout
    pos = {}
    for snode, node in mapping.items():
        spos = agraph.get_node(snode).attr["pos"]
        pos[node] = tuple(map(float, spos.split(",")))

    # normalize to unit square
    xmin = ymin = zmin = float("inf")
    xmax = ymax = zmaz = float("-inf")
    for x, y, *maybe_z in pos.values():
        xmin = min(xmin, x)
        xmax = max(xmax, x)
        ymin = min(ymin, y)
        ymax = max(ymax, y)
        for z in maybe_z:
            zmin = min(zmin, z)
            zmaz = max(zmaz, z)

    for node, (x, y, *maybe_z) in pos.items():
        pos[node] = (
            2 * (x - xmin) / (xmax - xmin) - 1,
            2 * (y - ymin) / (ymax - ymin) - 1,
            *(2 * (z - zmin) / (zmaz - zmin) - 1 for z in maybe_z),
        )

    return pos


HAS_FA2 = importlib.util.find_spec("fa2") is not None
HAS_PYGRAPHVIZ = importlib.util.find_spec("pygraphviz") is not None


def get_nice_pos(
    graph: Any,
    *,
    dim: Any = 2,
    layout: Any = "auto",
    initial_layout: Any = "auto",
    iterations: Any = "auto",
    k: Any = None,
    use_forceatlas2: Any = False,
    flatten: Any = False,
) -> Any:
    if (layout == "auto") and HAS_PYGRAPHVIZ:
        layout = "neato"

    if layout in ("dot", "neato", "fdp", "sfdp"):
        pos = layout_pygraphviz(graph, prog=layout, dim=dim)

        if dim == 2:
            pos = massage_pos(pos, flatten=flatten)

        return pos

    import networkx as nx

    if layout != "auto":
        initial_layout = layout
        iterations = 0

    if initial_layout == "auto":
        # automatically select
        if len(graph) <= 100:
            # usually nicest
            initial_layout = "kamada_kawai"
        else:
            # faster, but not as nice
            initial_layout = "spectral"

    if iterations == "auto":
        # the smaller the graph, the more iterations we can afford
        iterations = max(200, 1000 - len(graph))

    if dim == 2.5:
        dim = 3
        project_back_to_2d = True
    else:
        project_back_to_2d = False

    # use spectral or other layout as starting point
    ly_opts = {"dim": dim} if dim != 2 else {}
    pos0 = getattr(nx, initial_layout + "_layout")(graph, **ly_opts)

    # and then relax remaining using spring layout
    if iterations:
        if use_forceatlas2 is True:
            # turn on for more than 1 node
            use_forceatlas2 = 1
        elif use_forceatlas2 in (0, False):
            # never turn on
            use_forceatlas2 = float("inf")

        should_use_fa2 = HAS_FA2 and (len(graph) > use_forceatlas2) and (dim == 2)

        if should_use_fa2:
            from fa2 import ForceAtlas2

            # NB: some versions of fa2 don't support the `weight_attr` option
            pos = ForceAtlas2(verbose=False).forceatlas2_networkx_layout(
                graph, pos=pos0, iterations=iterations
            )
        else:
            pos = nx.spring_layout(
                graph,
                pos=pos0,
                k=k,
                dim=dim,
                iterations=iterations,
            )
    else:
        pos = pos0

    if project_back_to_2d:
        # project back to 2d
        pos = {k: v[:2] for k, v in pos.items()}
        dim = 2

    if dim == 2:
        # finally rotate them to cover a small vertical span
        pos = massage_pos(pos)

    return pos


def _first_span(tree: Any) -> Any:
    spans = tree.get_spans()
    if not spans:
        raise ValueError("This contraction tree has no spanning tree embedding.")
    return spans[0]


@show_and_close
@use_neutral_style
def plot_tree(
    tree: Any,
    layout: Any = "ring",
    hypergraph_layout: Any = "auto",
    hypergraph_layout_opts: Any = None,
    k: Any = 0.01,
    iterations: Any = 500,
    span: Any = None,
    order: Any = None,
    order_y_pow: Any = 1.0,
    edge_scale: Any = 1.0,
    node_scale: Any = 1.0,
    highlight: Any = (),
    edge_color: Any = "size",
    edge_colormap: Any = "GnBu",
    edge_max_width: Any = None,
    node_colormap: Any = "YlOrRd",
    node_color: Any = "flops",
    node_max_size: Any = None,
    figsize: Any = (5, 5),
    raw_edge_color: Any = None,
    raw_edge_alpha: Any = None,
    tree_root_height: Any = True,
    tree_alpha: Any = 0.8,
    colorbars: Any = True,
    plot_raw_graph: Any = True,
    plot_leaf_labels: Any = False,
    ax: Any = None,
) -> Any:
    """Plot a contraction tree using matplotlib."""
    import matplotlib as mpl
    import networkx as nx
    from matplotlib import pyplot as plt

    hypergraph_layout_opts = (
        {} if hypergraph_layout_opts is None else dict(hypergraph_layout_opts)
    )
    hypergraph_layout_opts.setdefault("layout", hypergraph_layout)

    if raw_edge_color is None:
        raw_edge_color = (0.5, 0.5, 0.5)
    if raw_edge_alpha is None:
        raw_edge_alpha = 0.5

    # draw the contraction tree
    graph_tree = tree_to_networkx(tree)
    leaves = tree.get_leaves_ordered()

    # set the tree edge and node sizes
    edge_weights = [
        edge_scale * 0.8 * graph_tree.edges[e]["size"] for e in graph_tree.edges
    ]
    node_weights = [
        node_scale * 8.0 * graph_tree.nodes[n]["flops"] for n in graph_tree.nodes
    ]

    # tree edge colors
    if edge_color == "order":
        ew_range = 0, tree.N - 1
        enorm = mpl.colors.Normalize(*ew_range, clip=True)
        if not isinstance(edge_colormap, mpl.colors.Colormap):
            edge_colormap = getattr(mpl.cm, edge_colormap)
        emapper = mpl.cm.ScalarMappable(norm=enorm, cmap=edge_colormap)
        edge_colors = [
            emapper.to_rgba(d["contraction"]) for _, _, d in graph_tree.edges(data=True)
        ]
    else:
        ew_range = min(edge_weights), max(edge_weights)
        enorm = mpl.colors.Normalize(*ew_range, clip=True)
        if not isinstance(edge_colormap, mpl.colors.Colormap):
            edge_colormap = getattr(mpl.cm, edge_colormap)
        emapper = mpl.cm.ScalarMappable(norm=enorm, cmap=edge_colormap)
        edge_colors = [emapper.to_rgba(x) for x in edge_weights]

    # tree node colors
    if node_color == "order":
        nw_range = 0, tree.N - 1
        nnorm = mpl.colors.Normalize(*nw_range, clip=True)
        if not isinstance(node_colormap, mpl.colors.Colormap):
            node_colormap = getattr(mpl.cm, node_colormap)
        nmapper = mpl.cm.ScalarMappable(norm=enorm, cmap=node_colormap)
        node_colors = [
            nmapper.to_rgba(d["contraction"]) for _, d in graph_tree.nodes(data=True)
        ]
    else:
        nw_range = min(node_weights), max(node_weights)
        nnorm = mpl.colors.Normalize(*nw_range, clip=True)
        if not isinstance(node_colormap, mpl.colors.Colormap):
            node_colormap = getattr(mpl.cm, node_colormap)
        nmapper = mpl.cm.ScalarMappable(norm=nnorm, cmap=node_colormap)
        node_colors = [nmapper.to_rgba(x) for x in node_weights]

    # plot the raw connectivity of the underlying graph
    if plot_raw_graph:
        hypergraph_tn = tree.get_hypergraph()
        graph_tn = hypergraph_tn.to_networkx(as_tree_leaves=tree.input_to_node)
        hypergraph_compute_plot_info_g(
            hypergraph_tn,
            graph_tn,
            highlight=highlight,
            edge_color=raw_edge_color,
            edge_alpha=raw_edge_alpha,
            centrality=False,
            sliced_inds=tree.sliced_inds,
        )
        any_hyper = graph_tn.graph["any_hyper"]

    if layout == "tent":
        # place raw graph first
        hypergraph_layout_opts.setdefault("flatten", True)
        pos = get_nice_pos(graph_tn, **hypergraph_layout_opts)

        xmin = min(v[0] for v in pos.values())
        xmax = max(v[0] for v in pos.values())

        if span is not None:
            # place the intermediates vertically above the leaf nodes that they
            # are mapped to in the span
            ymax = max(v[1] for v in pos.values())
            if span is True:
                span = _first_span(tree)
            for node in graph_tree.nodes:
                if tree.is_leaf(node):
                    continue
                raw_pos = pos[span[node]]
                pos[node] = (
                    raw_pos[0],
                    ymax + tree.get_extent(node) * (xmax - xmin) / tree.N,
                )

        elif order is not None:
            if order is True:
                order = None
            ymax = max(v[1] for v in pos.values())
            for i, (p, _, _) in enumerate(tree.traverse(order)):
                x_av, y_av = 0.0, 0.0
                for ti in tree.get_subgraph(p):
                    coo_i = pos[tree.input_to_node(ti)]
                    x_av += coo_i[0] / tree.get_extent(p)
                    y_av += coo_i[1] / tree.get_extent(p)
                y_av = (
                    ymax
                    + float(tree_root_height)
                    * (xmax - xmin)
                    * ((i + 1) / tree.N) ** order_y_pow
                )
                pos[p] = (x_av, y_av)

        else:
            # place the top of the tree
            pos[tree.root] = (0, float(tree_root_height) * (xmax - xmin))
            # layout the tree nodes between bottom and top
            # first need to filter out TN nodes not appearing in tree
            tree_pos = {k: v for k, v in pos.items() if k in graph_tree.nodes}
            pos.update(
                nx.spring_layout(
                    graph_tree,
                    fixed=tree_pos,
                    pos=tree_pos,
                    k=k,
                    iterations=iterations,
                )
            )

    elif layout == "ring":
        # work out a layout based on leaves in circle
        pos = {tree.root: (0, 0)}
        for i, x in enumerate(leaves):
            pos[x] = (
                math.sin(2 * math.pi * i / tree.N),
                math.cos(2 * math.pi * i / tree.N),
            )
        # layout the remaining tree nodes
        pos = nx.spring_layout(
            graph_tree, fixed=pos, pos=pos, k=k, iterations=iterations
        )
        # if there are hyperedges layout the faux-nodes
        if plot_raw_graph and any_hyper:
            fixed_raw = {k: v for k, v in pos.items() if k in leaves}
            pos.update(
                nx.spring_layout(
                    graph_tn,
                    fixed=fixed_raw,
                    pos=fixed_raw,
                    k=k,
                    iterations=iterations,
                )
            )

    elif layout == "span":
        # place raw graph first
        hypergraph_layout_opts.setdefault("flatten", False)
        pos = get_nice_pos(graph_tn, **hypergraph_layout_opts)
        if span is None:
            span = _first_span(tree)
        pos.update({node: pos[span[node]] for node in graph_tree.nodes})

    created_ax = ax is None
    if created_ax:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        ax.set_aspect("equal")
        ax.axis("off")
    else:
        fig = None

    if plot_raw_graph:
        nx.draw_networkx_edges(
            graph_tn,
            pos=pos,
            ax=ax,
            width=[graph_tn.edges[e]["width"] for e in graph_tn.edges],
            style=[graph_tn.edges[e]["style"] for e in graph_tn.edges],
            edge_color=[graph_tn.edges[e]["color"] for e in graph_tn.edges],
        )

    if plot_leaf_labels:
        nx.draw_networkx_labels(
            graph_tn,
            pos=pos,
            ax=ax,
            labels={k: int(next(iter(k))) for k in graph_tn.nodes},
        )

    if edge_max_width is not None:
        edge_weights = [min(e, edge_max_width) for e in edge_weights]
    if node_max_size is not None:
        node_weights = [min(n, node_max_size) for n in node_weights]

    nx.draw_networkx_edges(
        graph_tree,
        pos=pos,
        ax=ax,
        width=edge_weights,
        edge_color=edge_colors,
        alpha=tree_alpha,
    )
    nx.draw_networkx_nodes(
        graph_tree,
        pos=pos,
        ax=ax,
        node_size=node_weights,
        node_color=node_colors,
        alpha=tree_alpha,
    )

    if colorbars and created_ax and fig is not None:
        min_size = math.log2(min(tree.get_size(x) for x in tree.info))
        max_size = math.log2(max(tree.get_size(x) for x in tree.info))
        edge_norm = mpl.colors.Normalize(vmin=min_size, vmax=max_size)
        ax_l = fig.add_axes((-0.02, 0.25, 0.02, 0.5))
        cb_l = mpl.colorbar.ColorbarBase(ax_l, cmap=edge_colormap, norm=edge_norm)
        cb_l.outline.set_visible(False)
        ax_l.yaxis.tick_left()
        ax_l.set(title="log2[SIZE]")

        min_flops = math.log10(min(max(tree.get_flops(x), 1) for x in tree.info))
        max_flops = math.log10(max(max(tree.get_flops(x), 1) for x in tree.info))
        node_norm = mpl.colors.Normalize(vmin=min_flops, vmax=max_flops)
        ax_r = fig.add_axes((1.0, 0.25, 0.02, 0.5))
        cb_r = mpl.colorbar.ColorbarBase(ax_r, cmap=node_colormap, norm=node_norm)
        cb_r.outline.set_visible(False)
        ax_r.yaxis.tick_right()
        ax_r.set(title="log10[FLOPS]")

    # with warnings.catch_warnings():
    #     warnings.simplefilter('ignore', UserWarning)
    #     plt.tight_layout()

    return fig, ax


@functools.wraps(plot_tree)
def plot_tree_ring(tree: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("tree_alpha", 0.97)
    kwargs.setdefault("raw_edge_alpha", 1 / 10)
    return plot_tree(tree, "ring", **kwargs)


@functools.wraps(plot_tree)
def plot_tree_tent(tree: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("tree_alpha", 0.7)
    kwargs.setdefault("raw_edge_alpha", 1 / 5)
    kwargs.setdefault("edge_scale", 1 / 2)
    kwargs.setdefault("node_scale", 1 / 3)
    return plot_tree(tree, "tent", **kwargs)


@functools.wraps(plot_tree)
def plot_tree_span(tree: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("edge_colormap", "viridis")
    kwargs.setdefault("edge_scale", 2)
    kwargs.setdefault("edge_max_width", 3)
    kwargs.setdefault("node_colormap", "plasma")
    kwargs.setdefault("node_scale", 2)
    kwargs.setdefault("node_max_size", 30)
    return plot_tree(tree, "span", **kwargs)
