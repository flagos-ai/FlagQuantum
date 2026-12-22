"""Exercise real headless renders and Altair chart serialization."""

import pytest

from flagquantum.simulation.tensor_network import array_examples as examples
from flagquantum.simulation.tensor_network import planning

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.fixture
def render():
    pytest.importorskip("networkx")
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    def draw(fn, *args, **kwargs):
        fig, ax = fn(*args, show_and_close=False, **kwargs)
        try:
            fig.canvas.draw()
            assert ax.has_data()
        finally:
            plt.close(fig)

    return draw


@pytest.mark.parametrize(
    "layout",
    [
        "flat",
        "ring",
        "span",
        "tent",
        "circuit",
        "rubberband",
        "contractions",
        "hypergraph",
    ],
)
def test_tree_layout(layout, render):
    tree = examples.rand_tree(8, 3, seed=42)
    render(getattr(tree, "plot_" + layout))


def test_ordered_tent_and_equation(render):
    render(examples.rand_tree(8, 3, seed=42).plot_tent, order=True)
    render(examples.rand_equation(8, 3, seed=42).draw)


def test_no_span(render, monkeypatch):
    tree = examples.rand_tree(8, 3, seed=42)
    monkeypatch.setattr(type(tree), "get_spans", lambda self: ())
    with pytest.raises(ValueError, match="no spanning tree embedding"):
        tree.plot_span(show_and_close=False)


@pytest.fixture
def search():
    con = examples.rand_equation(12, 3, seed=42)
    opt = planning.HyperOptimizer(
        methods=["greedy"], parallel=False, max_repeats=8, optlib="random"
    )
    opt.search(con.inputs, con.output, con.size_dict)
    return opt


@pytest.fixture
def slicer():
    tree = examples.rand_tree(12, 3, seed=42)
    sf = planning.SliceFinder(tree, target_size=tree.max_size() // 2)
    sf.search()
    return sf


def test_search_plots(render, search):
    render(search.plot_trials)
    render(search.plot_scatter)
    render(search.plot_parameters_parallel, "greedy")


def test_slicing_plot(render, slicer):
    pytest.importorskip("seaborn")
    render(slicer.plot_slicings)


def test_charts(search, slicer):
    pytest.importorskip("altair")
    pytest.importorskip("pandas")
    from flagquantum.simulation.tensor_network.planning.visualization.plot import (
        tree_to_df,
    )

    tree = examples.rand_tree(8, 3, seed=42)
    assert sorted(tree_to_df(tree)["stage"]) == sorted(
        tree.get_extent(k) for k in tree.children
    )
    for fn in [
        tree.plot_contractions_alt,
        search.plot_trials_alt,
        search.plot_scatter_alt,
        slicer.plot_slicings_alt,
    ]:
        assert fn().to_dict()["$schema"]
