"""Hypergraph, circuit, flat and rubber-band diagrams.

Derived from ``cotengra/plot.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native plotting, modular layout and typing.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import collections
import math
from typing import Any

from .plot_styles import show_and_close, use_neutral_style
from .plot_tree import (
    get_nice_pos,
    hypergraph_compute_plot_info_g,
)


@show_and_close
@use_neutral_style
def plot_hypergraph(
    hypergraph: Any,
    *,
    edge_color: Any = True,
    node_color: Any = True,
    highlight: Any = (),
    centrality: Any = "simple",
    colormap: Any = "plasma",
    pos: Any = None,
    dim: Any = 2,
    layout: Any = "auto",
    initial_layout: Any = "auto",
    iterations: Any = "auto",
    k: Any = None,
    use_forceatlas2: Any = False,
    flatten: Any = False,
    node_size: Any = None,
    node_scale: Any = 1.0,
    edge_alpha: Any = 1 / 3,
    edge_style: Any = "solid",
    hyperedge_style: Any = "dashed",
    draw_edge_labels: Any = None,
    fontcolor: Any = (0.5, 0.5, 0.5),
    edge_labels_font_size: Any = 8,
    edge_labels_font_family: Any = "monospace",
    node_labels_font_size: Any = 10,
    node_labels_font_family: Any = "monospace",
    info: Any = None,
    ax: Any = None,
    figsize: Any = (5, 5),
) -> Any:
    from .schematic import Drawing

    if draw_edge_labels is None:
        draw_edge_labels = len(hypergraph) <= 20

    graph = hypergraph.to_networkx()
    hypergraph_compute_plot_info_g(
        hypergraph=hypergraph,
        graph=graph,
        highlight=highlight,
        node_color=node_color,
        edge_color=edge_color,
        edge_alpha=edge_alpha,
        edge_style=edge_style,
        colormap=colormap,
        centrality=centrality,
        hyperedge_style=hyperedge_style,
    )

    if pos is None:
        pos = get_nice_pos(
            graph,
            dim=dim,
            layout=layout,
            initial_layout=initial_layout,
            iterations=iterations,
            k=k,
            use_forceatlas2=use_forceatlas2,
            flatten=flatten,
        )

    if node_size is None:
        # compute a base size using the position and number of tensors
        # first get plot volume (taken from quimb.tensor.drawing.py):
        node_packing_factor = hypergraph.num_nodes**-0.45
        xs, ys, *zs = zip(*pos.values(), strict=False)
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        # if there only a few tensors we don't want to limit the node size
        # because of flatness, also don't allow the plot volume to go to zero
        xrange = max(((xmax - xmin) / 2, node_packing_factor, 0.1))
        yrange = max(((ymax - ymin) / 2, node_packing_factor, 0.1))
        plot_volume = xrange * yrange
        if zs:
            zmin, zmax = min(zs[0]), max(zs[0])
            zrange = max(((zmax - zmin) / 2, node_packing_factor, 0.1))
            plot_volume *= zrange
        # in total we account for:
        #     - user specified scaling
        #     - number of tensors
        #     - how flat the plot area is (flatter requires smaller nodes)
        node_size = 0.2 * node_scale * node_packing_factor * plot_volume**0.5

    if info is not None:
        info["node_size"] = node_size

    d = Drawing(ax=ax, figsize=figsize)

    edge_label_opts = dict(
        color=fontcolor,
        fontsize=edge_labels_font_size,
        family=edge_labels_font_family,
    )
    node_label_opts = dict(
        color=fontcolor,
        fontsize=node_labels_font_size,
        family=node_labels_font_family,
    )

    for n, ndata in graph.nodes(data=True):
        d.circle(
            pos[n],
            radius=node_size,
            color=ndata["color"],
        )
        if draw_edge_labels:
            d.text(pos[n], text=ndata["label"], **node_label_opts)

    for na, nb, edata in graph.edges(data=True):
        if "multi" not in edata:
            if draw_edge_labels and edata["label"]:
                text = dict(text=edata["label"], **edge_label_opts)
            else:
                text = None

            d.line(
                pos[na],
                pos[nb],
                color=edata["color"],
                linewidth=edata["width"],
                linestyle=edata["style"],
                text=text,
            )
        else:
            import numpy as np

            multidata = edata["multi"]
            colors = (edata["color"], *multidata["colors"])
            widths = (edata["width"], *multidata["widths"])
            styles = (edata["style"], *multidata["styles"])
            labels = (edata["label"], *multidata["labels"])

            ne = len(colors)
            offsets = np.linspace(-0.05 * ne, 0.05 * ne, ne)

            for i in range(ne):
                if draw_edge_labels and labels[i]:
                    text = dict(text=labels[i], **edge_label_opts)
                else:
                    text = None

                d.line_offset(
                    pos[na],
                    pos[nb],
                    offset=offsets[i],
                    color=colors[i],
                    linewidth=widths[i],
                    linestyle=styles[i],
                    text=text,
                )

    if info is not None and "pos" in info:
        info["pos"] = pos

    return d.fig, d.ax


@show_and_close
def plot_tree_rubberband(
    tree: Any,
    order: Any = None,
    colormap: Any = "Spectral",
    with_edge_labels: Any = None,
    with_node_labels: Any = None,
    highlight: Any = (),
    centrality: Any = False,
    layout: Any = "auto",
    node_size: Any = None,
    node_color: Any = (0.5, 0.5, 0.5, 1.0),
    edge_color: Any = (0.5, 0.5, 0.5),
    edge_alpha: Any = 1 / 3,
    edge_style: Any = "solid",
    hyperedge_style: Any = "dashed",
    draw_edge_labels: Any = None,
    edge_labels_font_size: Any = 8,
    edge_labels_font_family: Any = "monospace",
    iterations: Any = 500,
    ax: Any = None,
    figsize: Any = (5, 5),
) -> Any:
    """Plot a ``ContractionTree`` using 'rubberbands' to represent intermediate
    contractions / subgraphs. This can be intuitive for small and / or  planar
    contractions.
    """
    import matplotlib as mpl

    from .schematic import Drawing

    hypergraph = tree.get_hypergraph()
    info: dict[str, Any] = {"pos": None}
    fig, ax = plot_hypergraph(
        hypergraph,
        highlight=highlight,
        centrality=centrality,
        layout=layout,
        node_size=node_size,
        node_color=node_color,
        edge_color=edge_color,
        edge_alpha=edge_alpha,
        edge_style=edge_style,
        hyperedge_style=hyperedge_style,
        draw_edge_labels=draw_edge_labels,
        edge_labels_font_size=edge_labels_font_size,
        edge_labels_font_family=edge_labels_font_family,
        iterations=iterations,
        figsize=figsize,
        info=info,
        show_and_close=False,
    )
    pos = info["pos"]
    r0 = info["node_size"]

    if isinstance(colormap, str):
        cmap = mpl.colormaps.get_cmap(colormap)
    else:
        cmap = colormap

    d = Drawing(ax=ax)

    counts: dict[int, int] = collections.defaultdict(int)
    for i, (p, _, _) in enumerate(tree.traverse()):
        nodes = tree.get_subgraph(p)
        pts = [pos[node] for node in nodes]
        for node in nodes:
            counts[node] += 1
        radius = [r0 + 0.01 * counts[node] for node in nodes]
        prog = i / max(1, tree.N - 2)
        color = cmap(prog)
        d.patch_around(
            pts,
            resolution=20,
            radius=radius,
            edgecolor=color,
            facecolor="none",
            linestyle="-",
            zorder=-prog,
        )

    return fig, ax


@show_and_close
def plot_tree_flat(
    tree: Any,
    edge_color: Any = True,
    leaf_color: Any = True,
    node_color: Any = (0.5, 0.5, 0.5, 0.5),
    hyperedge_style: Any = "dashed",
    multiedge_spread: Any = 0.05,
    multiedge_smoothing: Any = 0.5,
    multiedge_midlength: Any = 0.5,
    fontcolor: Any = (0.5, 0.5, 0.5),
    edge_labels_font_size: Any = 6,
    edge_labels_font_family: Any = "monospace",
    node_labels_font_size: Any = 8,
    node_labels_font_family: Any = "monospace",
    show_sliced: Any = True,
    figsize: Any = None,
) -> Any:
    """Plot a ``ContractionTree`` as a flat, 2D diagram, including all indices
    at every intermediate contraction. This can be useful for small
    contractions, and does not require any graph layout algorithm.

    Parameters
    ----------
    tree : ContractionTree
        The contraction tree to plot.
    edge_color : bool or color, optional
        Whether to color the edges, or a specific color to use. If ``True``
        (default), each edge will be colored according to a hash of its index.
    leaf_color : bool or color, optional
        Whether to color the input nodes, or a specific color to use. If
        ``True`` (default), each leaf node will be colored with an
        automatically generated sequence according to its linear position in
        the input.
    node_color : bool or color, optional
        Whether to color the intermediate nodes, or a specific color to use. If
        ``True`` (default), each intermediate node will be colored with the
        average color of its children.
    hyperedge_style : str, optional
        The linestyle to use for hyperedges, i.e. indices that don't appeary
        exactly twice on either inputs or the output.
    multiedge_spread : float, optional
        The spread of multi-edges between nodes.
    multiedge_smoothing : float, optional
        The smoothing of multi-edges between nodes.
    multiedge_midlength : float, optional
        The midlength of multi-edges between nodes.
    fontcolor : color, optional
        The color to use for edge and node labels.
    edge_labels_font_size : int, optional
        The font size to use for edge labels.
    edge_labels_font_family : str, optional
        The font family to use for edge labels.
    node_labels_font_size : int, optional
        The font size to use for node labels.
    node_labels_font_family : str, optional
        The font family to use for node labels.
    show_sliced : bool, optional
        Whether to list sliced indices at the top left.
    figsize : tuple, optional
        The size of the figure to create, if not specified will be based on the
        number of nodes in the tree.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure containing the plot.
    ax : matplotlib.axes.Axes
        The axes containing the plot.
    """
    import math

    import numpy as np

    from .schematic import Drawing, auto_colors, average_color, hash_to_color

    if figsize is None:
        figsize = (2 * tree.N**0.5, 2 * tree.N**0.5)

    edge_label_opts = dict(
        color=fontcolor,
        fontsize=edge_labels_font_size,
        family=edge_labels_font_family,
    )
    node_label_opts = dict(
        color=fontcolor,
        fontsize=node_labels_font_size,
        family=node_labels_font_family,
    )

    d = Drawing(figsize=figsize)

    # order the leaves are contracted in
    leaf_order = {leaf: i for i, leaf in enumerate(tree.get_leaves_ordered())}

    if edge_color is True:
        edge_colors = {ix: hash_to_color(ix) for ix in tree.size_dict}
    else:
        edge_colors = dict.fromkeys(tree.size_dict, edge_color)

    if leaf_color is True:
        node_colors = {
            leaf: c
            for leaf, c in zip(tree.gen_leaves(), auto_colors(tree.N), strict=False)
        }
    else:
        node_colors = dict.fromkeys(tree.gen_leaves(), leaf_color)

    hyperedges = {ix for ix, cnt in tree.appearances.items() if cnt != 2}

    xyl: tuple[float, float]
    xyr: tuple[float, float]
    xyp: tuple[float, float]
    offsets: Any
    text_centers: Any
    # position of each node
    pos: dict[Any, tuple[float, float]] = {}
    for i, (p, left, r) in enumerate(tree.traverse(), 1):
        if tree.is_leaf(left):
            # left is a leaf
            xyl = pos[left] = (leaf_order[left], i - 1)
            tid = tree.node_to_input(left)
            d.circle(xyl, color=node_colors[left])
            d.text(xyl, str(tid), **node_label_opts)
        else:
            xyl = pos[left]

        if tree.is_leaf(r):
            # right is a leaf
            xyr = pos[r] = (leaf_order[r], i - 1)
            tid = tree.node_to_input(r)
            d.circle(xyr, color=node_colors[r])
            d.text(xyr, str(tid), **node_label_opts)
        else:
            xyr = pos[r]

        # position of parent is average of children
        xyp = ((xyl[0] + xyr[0]) / 2, i)
        pos[p] = xyp

        if node_color is True:
            # average color of children
            node_colors[p] = average_color((node_colors[left], node_colors[r]))
        else:
            node_colors[p] = node_color

        for xyc, edges in [
            (xyl, sorted(tree.get_legs(left), reverse=True)),
            (xyr, sorted(tree.get_legs(r))),
        ]:
            ne = len(edges)

            if ne == 1:
                offsets = [0.0]
                text_centers = [0.5]
            else:
                offsets = np.linspace(-multiedge_spread * ne, multiedge_spread * ne, ne)
                text_centers = np.linspace(3 / 4, 1 / 4, ne)

            for ix, offset, text_center in zip(
                edges, offsets, text_centers, strict=False
            ):
                d.line_offset(
                    xyc,
                    xyp,
                    offset,
                    relative=False,
                    color=edge_colors[ix],
                    linewidth=math.log2(tree.size_dict.get(ix, 2)),
                    linestyle=hyperedge_style if ix in hyperedges else "-",
                    smoothing=multiedge_smoothing,
                    midlength=multiedge_midlength,
                    text=dict(text=ix, center=text_center, **edge_label_opts),
                )

        # draw intermediate node
        d.circle(xyp, color=node_colors[p])

    ne = len(tree.get_legs(tree.root))
    if ne:
        xyp = pos[tree.root]
        offsets = np.linspace(-multiedge_spread * ne, multiedge_spread * ne, ne)
        for ix, offset in zip(tree.get_legs(tree.root), offsets, strict=False):
            xym = (xyp[0] + offset, tree.N - 0.5)
            xyo = (xyp[0] + offset, tree.N)
            d.curve(
                [xyp, xym, xyo],
                color=edge_colors[ix],
                zorder=0,
                linewidth=math.log2(tree.size_dict.get(ix, 2)),
                linestyle=hyperedge_style if ix in hyperedges else "-",
            )
            d.text(xyo, f"{ix}\n", **edge_label_opts)

    if tree.has_preprocessing():
        for i in tree.preprocessing:
            node = tree.input_to_node(i)
            x, y = pos[node]
            d.circle(
                (x, y - 1),
                color=node_colors[node],
            )
            edges = [ix for ix in tree.inputs[i][::-1] if ix not in tree.sliced_inds]
            ne = len(edges)

            if ne == 1:
                offsets = [0.0]
                text_centers = [0.5]
            else:
                offsets = np.linspace(-multiedge_spread * ne, multiedge_spread * ne, ne)
                text_centers = np.linspace(3 / 4, 1 / 4, ne)

            for ix, offset, text_center in zip(
                edges, offsets, text_centers, strict=False
            ):
                d.line_offset(
                    (x, y - 1),
                    (x, y),
                    offset,
                    relative=False,
                    color=edge_colors[ix],
                    linewidth=math.log2(tree.size_dict.get(ix, 2)),
                    linestyle=hyperedge_style if ix in hyperedges else "-",
                    smoothing=multiedge_smoothing,
                    midlength=multiedge_midlength,
                    text=dict(text=ix, center=text_center, **edge_label_opts),
                )

    if tree.sliced_inds and show_sliced:
        d.label_ax(
            x=0.1,
            y=0.8,
            text=f"$\\sum_{{{','.join(tree.sliced_inds)}}}$",
            color=fontcolor,
        )

    return d.fig, d.ax


@show_and_close
def plot_tree_circuit(
    tree: Any,
    edge_colormap: Any = "GnBu",
    edge_max_width: Any = None,
    node_colormap: Any = "YlOrRd",
    node_max_size: Any = None,
    figsize: Any = None,
) -> Any:
    import matplotlib as mpl
    import numpy as np

    from .schematic import Drawing

    if figsize is None:
        figsize = (tree.N**0.75, tree.N**0.75)

    d = Drawing(figsize=figsize)

    # edge coloring -> node size
    if edge_max_width is None:
        edge_max_width = math.log2(tree.max_size())

    ew_range = 0, edge_max_width
    enorm = mpl.colors.Normalize(*ew_range, clip=True)
    if not isinstance(edge_colormap, mpl.colors.Colormap):
        edge_colormap = getattr(mpl.cm, edge_colormap)
    emapper = mpl.cm.ScalarMappable(norm=enorm, cmap=edge_colormap)

    # edge coloring -> node flops
    if node_max_size is None:
        node_max_size = math.log2(max(map(tree.get_flops, tree.children)))

    nw_range = 0, node_max_size
    nnorm = mpl.colors.Normalize(*nw_range, clip=True)
    if not isinstance(node_colormap, mpl.colors.Colormap):
        node_colormap = getattr(mpl.cm, node_colormap)
    nmapper = mpl.cm.ScalarMappable(norm=nnorm, cmap=node_colormap)

    pos = {tree.root: (0, 0)}
    queue = [tree.root]
    while queue:
        # process tree in reverse depth first order
        p = queue.pop(0)
        px, py = pos[p]
        left, r = tree.children[p]

        # we do all of right contractions first
        pos[r] = (px - 1, py - 1)
        pos[left] = (px - tree.get_extent(r), py)

        if not tree.is_leaf(left):
            queue.append(left)
        else:
            i = tree.node_to_input(left)
            d.text(
                pos[left],
                f"{i}",
                color=(0.5, 0.5, 0.5, 0.5),
                fontsize=20 * tree.N**-0.25,
                rotation=-90,
                ha="right",
                va="center",
                family="monospace",
            )
        if not tree.is_leaf(r):
            queue.append(r)
        else:
            i = tree.node_to_input(r)
            d.text(
                pos[r],
                f"{i}",
                color=(0.5, 0.5, 0.5, 0.5),
                fontsize=20 * tree.N**-0.25,
                rotation=-45,
                ha="right",
                va="top",
                family="monospace",
            )

        left_width = math.log2(tree.get_size(left))
        right_width = math.log2(tree.get_size(r))
        parent_color = math.log2(tree.get_flops(p))

        d.line(
            pos[left],
            pos[p],
            color=emapper.to_rgba(np.asarray(left_width)),
            linewidth=5 * left_width / edge_max_width,
        )
        d.line(
            pos[r],
            pos[p],
            color=emapper.to_rgba(np.asarray(right_width)),
            linewidth=5 * right_width / edge_max_width,
        )
        d.circle(
            pos[p],
            color=nmapper.to_rgba(np.asarray(parent_color)),
            radius=0.3 * parent_color / node_max_size,
            linewidth=0,
        )

    return d.fig, d.ax
