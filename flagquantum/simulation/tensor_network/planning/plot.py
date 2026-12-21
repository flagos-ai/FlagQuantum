"""Search, slicing and contraction diagnostics.

Derived from ``cotengra/plot.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native plotting, modular layout and typing.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import collections
import functools
import itertools
import math
from typing import Any

from .plot_diagrams import (
    plot_hypergraph,
    plot_tree_circuit,
    plot_tree_flat,
    plot_tree_rubberband,
)
from .plot_styles import show_and_close, use_neutral_style
from .plot_tree import (
    get_nice_pos,
    hypergraph_compute_plot_info_g,
    layout_pygraphviz,
    massage_pos,
    plot_tree,
    plot_tree_ring,
    plot_tree_span,
    plot_tree_tent,
    rotate,
    span,
    tree_to_networkx,
)


def plot_trials_alt(
    self: Any, y: Any = None, width: Any = 800, height: Any = 300
) -> Any:
    """Plot the trials interactively using altair."""
    import altair as alt
    import pandas as pd

    df = self.to_df()

    if y is None:
        y = self.minimize

    if y == "size":
        best_y = math.log2(self.best[y])
        ylabel = "log2[SIZE]"
    if y == "flops":
        best_y = math.log10(self.best[y])
        ylabel = "log10[FLOPS]"

    hline = (
        alt.Chart(pd.DataFrame({"best": [best_y]}))
        .mark_rule(strokeDash=[2, 2], color="grey")
        .encode(y="best:Q")
    )

    scatter = (
        alt.Chart(df)
        .mark_point()
        .encode(
            x="run:Q",
            y=alt.Y("{}:Q".format(y), title=ylabel),
            size=alt.Size(
                "random_strength:Q",
                scale=alt.Scale(range=[50, 150], type="log"),
                legend=None,
            ),
            color="method:N",
            tooltip=list(df.columns),
        )
    )

    return (
        (hline + scatter)
        .properties(
            width=width,
            height=height,
        )
        .configure_axis(gridColor="rgb(248, 248, 248)")
    ).interactive()


_scatter_labels = {
    "size": "log2[SIZE]",
    "flops": "log10[FLOPS]",
    "write": "log10[WRITE]",
}


@show_and_close
@use_neutral_style
def plot_scatter(
    self: Any,
    x: Any = "size",
    y: Any = "flops",
    ylim: Any = None,
    cumulative_time: Any = False,
    plot_best: Any = False,
    figsize: Any = (5, 5),
) -> Any:
    import matplotlib.pyplot as plt

    from .cost import get_score_fn
    from .schematic import hash_to_color

    factor = None
    if x not in ("trial", "score", "time"):
        xminimize = get_score_fn(x)
        x = getattr(xminimize, "name", x)
        factor = getattr(xminimize, "factor", 64)
    if y not in ("trial", "score"):
        yminimize = get_score_fn(y)
        y = getattr(yminimize, "name", y)
        factor = getattr(yminimize, "factor", 64)

    if factor is None:
        factor = 64

    count = len(self.scores)
    data: Any = collections.defaultdict(lambda: collections.defaultdict(list))

    ttotal = 0
    best = float("inf")
    bestx = []
    besty = []

    for i in range(count):
        method = self.method_choices[i]
        data_method = data[method]

        data_method["trial"].append(i)
        if cumulative_time:
            ttotal += self.times[i]
            data_method["time"].append(ttotal)
        else:
            data_method["time"].append(self.times[i])

        scorei = self.scores[i]
        sizei = math.log2(self.costs_size[i])
        f = self.costs_flops[i]
        w = self.costs_write[i]
        flopsi = math.log10(f)
        writei = math.log10(w)
        comboi = math.log10(f + factor * w)

        data_method["score"].append(scorei)
        data_method["size"].append(sizei)
        data_method["flops"].append(flopsi)
        data_method["write"].append(writei)
        data_method["combo"].append(comboi)

        if data_method[y][-1] < best:
            bestx.append(data_method[x][-1])
            besty.append(best)
            best = data_method[y][-1]
            bestx.append(data_method[x][-1])
            besty.append(best)

    bestx.append(data_method[x][-1])
    besty.append(best)

    def parse_label(z: Any) -> Any:
        if z == "size":
            return "log2[SIZE]"
        if z in ("flops", "write"):
            return f"log10[{z.upper()}]"
        if z == "combo":
            return f"log10[FLOPS + {factor} * WRITE]"
        return z.upper()

    xlabel = parse_label(x)
    ylabel = parse_label(y)

    markers = itertools.cycle("oXsvPD^h*p<d8>H")

    fig, ax = plt.subplots(figsize=figsize)

    for method, datum in sorted(data.items()):
        ax.scatter(
            datum[x],
            datum[y],
            color=hash_to_color(method),
            marker=next(markers),
            label=method,
            edgecolor="white",
        )

    if plot_best:
        ax.plot(
            bestx,
            besty,
            color=(0, 0.7, 0.3, 0.5),
            zorder=10,
        )
        ax.text(
            bestx[-1],
            besty[-1],
            f"{besty[-1]:.2f}",
            ha="left",
            va="center",
            color=(0, 0.7, 0.3),
            fontsize=8,
        )

    ax.grid(True, color=(0.5, 0.5, 0.5), which="major", alpha=0.1)
    ax.set_axisbelow(True)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=(len(data) * 6) // len(data),
        framealpha=0,
        handlelength=0,
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if ylim is not None:
        ax.set_ylim(*ylim)

    return fig, ax


def plot_trials(
    self: Any,
    *,
    x: Any = "trial",
    y: Any = "score",
    figsize: Any = (8, 3),
    cumulative_time: Any = True,
    plot_best: Any = True,
    **kwargs: Any,
) -> Any:
    return plot_scatter(
        self,
        x=x,
        y=y,
        figsize=figsize,
        cumulative_time=cumulative_time,
        plot_best=plot_best,
        **kwargs,
    )


def plot_scatter_alt(
    self: Any,
    x: Any = "size",
    y: Any = "flops",
    color: Any = "run:Q",
    color_scheme: Any = "purplebluegreen",
    shape: Any = "method:N",
    width: Any = 400,
    height: Any = 400,
) -> Any:
    """Plot the trials total flops vs max size."""
    import altair as alt

    df = self.to_df()
    scatter = (
        alt.Chart(df)
        .mark_point()
        .encode(
            x=alt.X(x, title=_scatter_labels[x], scale=alt.Scale(zero=False)),
            y=alt.Y(y, title=_scatter_labels[y], scale=alt.Scale(zero=False)),
            size=alt.Size(
                "random_strength:Q",
                scale=alt.Scale(range=[50, 150], type="log"),
                legend=None,
            ),
            shape=alt.Shape(shape),
            color=alt.Color(color, scale=alt.Scale(scheme=color_scheme)),
            tooltip=list(df.columns),
        )
    )
    return (
        scatter.properties(
            width=width,
            height=height,
        ).configure_axis(gridColor="rgb(248, 248, 248)")
    ).interactive()


def logxextrapolate(p1: Any, p2: Any, x: Any) -> Any:
    x1, y1 = p1
    x2, y2 = p2
    # Calculate the slope (m) and intercept (b) in log-x space
    m = (y2 - y1) / (math.log(x2) - math.log(x1))
    b = y1 - m * math.log(x1)
    return m * math.log(x) + b


def mapper(y: Any, x: Any, mn: Any, mx: Any) -> Any:
    return (x, (y - mn) / (mx - mn))


def mapper_cat(c: Any, x: Any, lookup: Any) -> Any:
    return (x, lookup[c])


@show_and_close
def plot_parameters_parallel(
    self: Any,
    method: Any,
    colormap: Any = "Spectral",
    smoothing: Any = 0.5,
    rasterized: Any = None,
    **drawing_opts: Any,
) -> Any:
    """Plot the parameter choices for a given method in parallel coordinates.

    Parameters
    ----------
    method : str
        The method to plot the parameter choices for.
    colormap : str, optional
        The colormap to use for coloring the curves.
    smoothing : float, optional
        The amount of smoothing to apply to the curves.
    rasterized : bool, optional
        Whether to rasterize the plot.
    drawing_opts : dict, optional
        Additional options to pass to the Drawing constructor.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure containing the plot.
    ax : matplotlib.axes.Axes
        The axes containing the plot.
    """
    import matplotlib as mpl

    from .schematic import Drawing

    # collect only rows with the same method
    columns: dict[str, list[Any]] = {"score": []}
    for m, p, s in zip(
        self.method_choices, self.param_choices, self.scores, strict=False
    ):
        if m != method:
            continue
        if not math.isfinite(s):
            # ignore nan and inf
            continue
        for k, v in p.items():
            try:
                columns[k].append(v)
            except KeyError:
                columns[k] = [v]
        columns["score"].append(s)

    ncol = len(columns)
    nrow = len(columns["score"])

    # determine ranges for mapping parameters into [0, 1]
    ranges: dict[str, Any] = {}
    mappers = {}
    order = sorted(columns, key=lambda k: (k == "score", k))
    for x, k in enumerate(order):
        vs = columns[k]
        if isinstance(vs[0], str):
            # categorical
            values = sorted(set(vs))
            ranges[k] = values
            lookup = {
                c: (0.5 if len(values) == 1 else x / (len(values) - 1))
                for x, c in enumerate(values)
            }
            mappers[k] = functools.partial(mapper_cat, x=x, lookup=lookup)
        else:
            # numerical
            mn = min(vs)
            mx = max(vs)
            ranges[k] = (mn, mx)
            mappers[k] = functools.partial(mapper, x=x, mn=mn, mx=mx)

    drawing_opts.setdefault("figsize", (2 * ncol, 2 * ncol))
    d = Drawing(**drawing_opts)

    # draw the curves through the mapped points
    # XXX: use np.nanquantile to map score colors, ignoring outliers
    cmap = mpl.colormaps.get_cmap(colormap)
    linewidth = logxextrapolate((1, 2), (1000, 0.5), nrow)
    alpha = logxextrapolate((1, 1.0), (1000, 0.25), nrow)
    if rasterized is None:
        rasterized = nrow > 64

    for i in range(nrow):
        coos = [mappers[k](columns[k][i]) for k in order]
        # last column is the score
        mapped_score = coos[-1][1]
        c = cmap(1 - mapped_score)
        d.curve(
            coos,
            color=c,
            alpha=alpha,
            linewidth=linewidth,
            smoothing=smoothing,
            # make best and worst appear on top, slightly prefer best
            zorder=1 + abs(0.51 - mapped_score),
            rasterized=rasterized,
        )

    # label the axes and data ranges
    for j, k in enumerate(ranges):
        d.line((j, 0), (j, 1), color=(0.5, 0.5, 0.5), linewidth=0.5)
        d.text((j, 1.2), k, color=(0.5, 0.5, 0.5))
        rk = ranges[k]
        if isinstance(rk, list):
            # categorical
            for o in rk:
                d.text(
                    mappers[k](o),
                    o,
                    color=(0.5, 0.5, 0.5),
                    va="bottom",
                    zorder=10,
                )
        else:
            # numerical
            d.text((j, 1.1), f"{ranges[k][1]:.4g}", color=(0.5, 0.5, 0.5))
            d.text((j, -0.1), f"{ranges[k][0]:.4g}", color=(0.5, 0.5, 0.5))

    return d.fig, d.ax


def tree_to_df(tree: Any) -> Any:
    import pandas as pd

    sizes = []
    isizes = []
    psizes = []
    flops = []
    stages = []
    scalings = []
    ranks = []

    for k in tree.info:
        if tree.get_flops(k) == 0:
            continue
        sizes.append(max(1, tree.get_size(k)))
        isizes.append(sum(map(tree.get_size, tree.children[k])))
        psizes.append(sizes[-1] + isizes[-1])
        flops.append(max(1, tree.get_flops(k)))
        stages.append(tree.get_extent(k))
        ranks.append(len(tree.get_legs(k)))
        scalings.append(len(tree.get_involved(k)))

    return pd.DataFrame(
        {
            "out-size": sizes,
            "input-size": isizes,
            "peak-size": psizes,
            "flops": flops,
            "stage": stages,
            "rank": ranks,
            "scaling": scalings,
        }
    )


@show_and_close
@use_neutral_style
def plot_contractions(
    tree: Any,
    order: Any = None,
    color_size: Any = (0.6, 0.4, 0.7),
    color_cost: Any = (0.3, 0.7, 0.5),
    figsize: Any = (8, 3),
) -> Any:
    import matplotlib.pyplot as plt

    sz = sum(tree.get_size(node) for node in tree.gen_leaves())

    sizes = []
    peaks = []
    costs = []
    for p, left, r in tree.traverse(order):
        sz += tree.get_size(p)
        peaks.append(math.log2(sz))
        sz -= tree.get_size(left)
        sz -= tree.get_size(r)
        sizes.append(math.log2(tree.get_size(p)))
        costs.append(math.log10(tree.get_flops(p)))

    cons = list(range(len(peaks)))

    fig, ax = plt.subplots(figsize=figsize)

    ax.set_xlabel("contraction")

    ax.plot(
        cons,
        peaks,
        color=color_size,
        marker="x",
        markersize=3,
        alpha=0.5,
        label="peak",
    )
    ax.plot(
        cons,
        sizes,
        color=color_size,
        marker="o",
        markersize=3,
        alpha=0.5,
        linestyle=(1, (1, 1)),
        label="write",
    )
    matrix = math.log2(tree.total_write())
    ax.axhline(
        matrix,
        color=color_size,
        xmax=0.04,
        linewidth=0.8,
    )
    ax.text(
        0,
        matrix,
        "total write",
        ha="left",
        va="center",
        color=color_size,
    )
    ax.spines["right"].set_color(color_size)
    ax.tick_params(axis="y", colors=color_size)
    ax.set_ylim(0, 1.06 * matrix)
    ax.set_ylabel("$\\log_2[SIZE]$", color=color_size)

    rax = ax.twinx()
    rax.spines["right"].set_visible(True)
    rax.spines["right"].set_color(color_cost)
    rax.tick_params(axis="y", colors=color_cost)
    rax.plot(
        cons,
        costs,
        color=color_cost,
        marker="s",
        markersize=3,
        alpha=0.5,
        linestyle=(0, (1, 1)),
        label="cost",
    )

    color_value = tree.contraction_cost(log=10)

    rax.axhline(
        color_value,
        color=color_cost,
        xmin=0.96,
        linewidth=0.8,
    )
    rax.text(
        cons[-1],
        color_value,
        "total cost",
        ha="right",
        va="center",
        color=color_cost,
    )
    rax.set_ylim(0, 1.03 * color_value)
    rax.set_ylabel("$\\log_{10}[COST]$", color=color_cost)

    ax.legend(ncol=2, bbox_to_anchor=(0.4, 1.00), loc="center")
    rax.legend(bbox_to_anchor=(0.7, 1.00), loc="center")

    return fig, ax


def plot_contractions_alt(
    tree: Any,
    x: Any = "peak-size",
    y: Any = "flops",
    color: Any = "stage",
    size: Any = "scaling",
    width: Any = 400,
    height: Any = 400,
    point_opacity: Any = 0.8,
    color_scheme: Any = "lightmulti",
    x_scale: Any = "log",
    y_scale: Any = "log",
    color_scale: Any = "log",
    size_scale: Any = "linear",
) -> Any:
    import altair as alt

    df = tree_to_df(tree)
    chart = alt.Chart(df)

    encoding = chart.encode(
        x=alt.X(x, scale=alt.Scale(type=x_scale, padding=10)),
        y=alt.Y(y, scale=alt.Scale(type=y_scale, padding=10)),
        color=alt.Color(color, scale=alt.Scale(scheme=color_scheme, type=color_scale)),
        size=alt.Size(size, scale=alt.Scale(type=size_scale)),
        tooltip=list(df.columns),
    )
    plot = encoding.mark_point(opacity=point_opacity)

    return (
        plot.configure_axis(gridColor="rgb(248,248,248)")
        .properties(width=width, height=height)
        .interactive()
    )


def slicefinder_to_df(slice_finder: Any, relative_flops: Any = False) -> Any:
    import pandas as pd

    all_ccs = sorted(slice_finder.costs.values(), key=lambda x: -x.size)
    maxsizes = [math.log2(x.size) for x in all_ccs]
    if relative_flops:
        newflops = [
            float(x.total_flops) / float(slice_finder.cost0.total_flops)
            for x in all_ccs
        ]
    else:
        newflops = [math.log10(x.total_flops) for x in all_ccs]

    numslices = [math.log2(x.nslices) for x in all_ccs]

    return pd.DataFrame(
        {
            "log2[SIZE]": maxsizes,
            "log10[FLOPS]": newflops,
            "log2[NSLICES]": numslices,
        }
    )


@show_and_close
def plot_slicings(
    slice_finder: Any,
    color_scheme: Any = "RdYlBu_r",
    relative_flops: Any = False,
    figsize: Any = (6, 3),
    point_opacity: Any = 0.8,
) -> Any:
    import matplotlib as mpl
    import seaborn as sns
    from matplotlib import pyplot as plt

    df = slicefinder_to_df(slice_finder, relative_flops=relative_flops)

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    sns.scatterplot(
        x="log2[SIZE]",
        y="log10[FLOPS]",
        hue="log2[NSLICES]",
        palette=color_scheme,
        data=df,
        alpha=point_opacity,
    )

    ax.set(xlim=(max(df["log2[SIZE]"] + 1), min(df["log2[SIZE]"] - 1)))
    ax.grid(True, c=(0.98, 0.98, 0.98))
    ax.set_axisbelow(True)
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()

    ax_cb = fig.add_axes((1.02, 0.25, 0.02, 0.55))
    nm = mpl.colors.Normalize(
        vmin=df["log2[NSLICES]"].min(), vmax=df["log2[NSLICES]"].max()
    )
    if not isinstance(color_scheme, mpl.colors.Colormap):
        color_scheme = getattr(mpl.cm, color_scheme)
    cb = mpl.colorbar.ColorbarBase(ax_cb, cmap=color_scheme, norm=nm)
    cb.outline.set_visible(False)

    # with warnings.catch_warnings():
    #     warnings.simplefilter('ignore', UserWarning)
    #     plt.tight_layout()

    return fig, ax


def plot_slicings_alt(
    slice_finder: Any, color_scheme: Any = "redyellowblue", relative_flops: Any = False
) -> Any:
    import altair as alt

    df = slicefinder_to_df(slice_finder, relative_flops=relative_flops)

    df["size"] = 2 ** df["log2[SIZE]"]
    df["flops"] = 10 ** df["log10[FLOPS]"]
    df["numslices"] = 2 ** df["log2[NSLICES]"]

    return (
        alt.Chart(df)
        .mark_point()
        .encode(
            x=alt.X(
                "size:Q",
                sort="descending",
                scale=alt.Scale(type="log", zero=False),
            ),
            y=alt.Y("flops:Q", scale=alt.Scale(type="log")),
            color=alt.Color(
                "numslices:Q",
                scale=alt.Scale(type="log", scheme=color_scheme),
                sort="descending",
            ),
            tooltip=list(df.columns),
        )
        .configure_axis(gridColor="rgb(248,248,248)")
        .interactive()
    )


def hypergraph_compute_plot_info_G(  # noqa: N802
    H: Any, G: Any, *args: Any, **kwargs: Any  # noqa: N803
) -> Any:
    """Apply the rendering attributes using the upstream graph keywords."""
    return hypergraph_compute_plot_info_g(H, G, *args, **kwargs)


__all__ = [
    "hypergraph_compute_plot_info_G",
    "tree_to_networkx",
    "hypergraph_compute_plot_info_g",
    "rotate",
    "span",
    "massage_pos",
    "layout_pygraphviz",
    "get_nice_pos",
    "plot_tree",
    "plot_tree_ring",
    "plot_tree_tent",
    "plot_tree_span",
    "plot_hypergraph",
    "plot_tree_rubberband",
    "plot_tree_flat",
    "plot_tree_circuit",
    "plot_trials_alt",
    "plot_scatter",
    "plot_trials",
    "plot_scatter_alt",
    "logxextrapolate",
    "mapper",
    "mapper_cat",
    "plot_parameters_parallel",
    "tree_to_df",
    "plot_contractions",
    "plot_contractions_alt",
    "slicefinder_to_df",
    "plot_slicings",
    "plot_slicings_alt",
    "show_and_close",
    "use_neutral_style",
]
