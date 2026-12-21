"""Reproducible network generators and equation interchange."""

import pytest

from flagquantum.simulation.tensor_network import array_examples as ex

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "name,args,options",
    [
        ("rand_equation", (12, 3), dict(n_out=3, n_hyper_in=2, n_hyper_out=1)),
        ("tree_equation", (11,), dict(n_outer=2)),
        ("perverse_equation", (6,), dict(n_outer=2)),
        ("randreg_equation", (8, 3), {}),
        ("lattice_equation", ((2, 3, 4),), dict(cyclic=(False, True, False))),
    ],
)
@pytest.mark.ftqc_reference
def test_generators(name, args, options):
    ref = pytest.importorskip("cotengra.utils")
    np = pytest.importorskip("numpy")
    if name == "randreg_equation":
        pytest.importorskip("networkx")
    native = getattr(ex, name)(*args, seed=736, **options)
    other = getattr(ref, name)(*args, seed=736, **options)
    assert native == other
    assert native.eq == other.eq
    assert native.get_hypergraph().edges == other.get_hypergraph().edges
    for a, b in zip(
        native.make_arrays(seed=248), other.make_arrays(seed=248), strict=True
    ):
        np.testing.assert_array_equal(a, b)


def test_random_tree_and_json(tmp_path):
    problem = ex.rand_equation(8, 3, n_out=2, seed=341)
    tree = ex.rand_tree(8, 3, n_out=2, seed=341)
    assert tree.is_complete()
    assert tree.get_shapes() == tuple(problem.shapes)
    path = tmp_path / "equation.json"
    ex.save_to_json(problem.inputs, problem.output, problem.size_dict, path)
    assert ex.load_from_json(path) == (
        problem.inputs,
        problem.output,
        problem.size_dict,
    )


@pytest.mark.ftqc_reference
def test_noninteger_graph_labels():
    nx = pytest.importorskip("networkx")
    graph = nx.path_graph(["left", "middle", "right"])
    con = ex.networkx_graph_to_equation(G=graph, seed=37)
    assert con.eq == "a,ab,b->"
    with pytest.raises(ValueError):
        ex.lattice_equation([3, 4], cyclic=[True])
