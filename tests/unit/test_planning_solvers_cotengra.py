"""Graph solver integration, PACE validation and real subprocess handling."""

import sys
from importlib import import_module

import pytest

from flagquantum.simulation.tensor_network.planning import (
    FlowCutterOptimizer,
    QuickBBOptimizer,
    list_hyper_functions,
)
from flagquantum.simulation.tensor_network.planning.hyper import base_trial_fn
from flagquantum.simulation.tensor_network.planning.pathfinders.igraph import (
    oe_to_igraph,
)
from flagquantum.simulation.tensor_network.planning.pathfinders.solvers import _run
from flagquantum.simulation.tensor_network.planning.treedecomp import (
    td_str_to_tree_decomposition,
    td_to_eo,
)

pytestmark = pytest.mark.unit

PROBLEM = ([(i, i + 1) for i in range(17)], (0, 17), {i: 2 + i % 3 for i in range(18)})
SMALL = ([("a",), ("a", "b"), ("b", "c"), ("c",)], (), dict.fromkeys("abc", 2))
PACE = "c example\ns td 2 2 3\nb 1 1 2\nb 2 2 3\n1 2\n"


@pytest.mark.ftqc_reference
def test_igraph_weights_and_merges():
    pytest.importorskip("igraph")
    if pytest.importorskip("cotengra").__version__ != "0.8.3":
        pytest.skip("requires cotengra 0.8.3")
    ref = import_module("cotengra.pathfinders.path_igraph")
    actual = oe_to_igraph(*PROBLEM, weight_nodes="linear")
    expected = ref.oe_to_igraph(*PROBLEM, weight_nodes="linear")
    assert actual.get_edgelist() == expected.get_edgelist()
    assert actual.vs["weight"] == expected.vs["weight"]
    assert actual.es["weight"] == expected.es["weight"]
    for method in ("walktrap", "betweenness"):
        tree = base_trial_fn(*PROBLEM, method, random_strength=0)["tree"]
        other = ref.trial_igraph_dendrogram(*PROBLEM, method=method, random_strength=0)
        assert tree.get_path() == other.get_path()


@pytest.mark.parametrize("method", ["spinglass", "labelprop"])
@pytest.mark.ftqc_reference
def test_igraph_communities(method):
    pytest.importorskip("igraph")
    tree = base_trial_fn(
        *PROBLEM, method, cutoff=5, super_optimize="greedy", check=True
    )["tree"]
    assert tree.is_complete()


@pytest.mark.ftqc_reference
def test_pace():
    pytest.importorskip("networkx")
    assert td_to_eo(td_str_to_tree_decomposition(PACE)).ordering == [1, 2, 3]
    assert td_to_eo(td_str_to_tree_decomposition("s td 1 2 2\nb 1 2 1")).ordering == [
        1,
        2,
    ]
    with pytest.raises(ValueError):
        td_str_to_tree_decomposition(PACE.rsplit("1 2", 1)[0])


def executable(tmp_path, script):
    path = tmp_path / "solver"
    path.write_text(f"#!{sys.executable}\nimport sys\n" + script, encoding="utf-8")
    path.chmod(0o700)
    return str(path)


@pytest.mark.skipif(sys.platform == "win32", reason="uses executable scripts")
@pytest.mark.ftqc_reference
def test_solver_protocols(tmp_path):
    pytest.importorskip("networkx")
    assert {"quickbb", "flowcutter"} <= set(list_hyper_functions())
    flow = FlowCutterOptimizer(
        executable=executable(
            tmp_path,
            "assert sys.stdin.readline().strip()=='p tw 3 2'\nassert sys.argv[1]=='-s'\n"
            f"print({PACE!r})",
        )
    )
    assert flow.build_tree(*SMALL).is_complete()
    assert flow.treewidth == 2
    quick = QuickBBOptimizer(
        executable=executable(
            tmp_path,
            """from pathlib import Path
def path(arg):
    return Path(sys.argv[sys.argv.index(arg)+1])
assert path('--cnffile').read_text().startswith('p cnf 3 2')
path('--statfile').write_text('stats')
path('--outfile').write_text('result')
print('Treewidth= 2')
print('1  2 3')
""",
        )
    )
    assert quick(*SMALL) == flow.tree.get_path()
    assert quick.statfile == "stats"
    assert quick.outfile == "result"
    assert quick.treewidth == 2


@pytest.mark.skipif(sys.platform == "win32", reason="uses executable scripts")
def test_invalid_solver_result(tmp_path):
    quick = QuickBBOptimizer(executable=executable(tmp_path, "print('1 1 3')"))
    with pytest.raises(ValueError, match="permutation"):
        quick(*SMALL)
    quick.executable = executable(tmp_path, "print('no result')")
    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match="three attempts"):
        quick(*SMALL)


def test_pipe_draining_and_timeout():
    out, err = _run(
        [
            sys.executable,
            "-c",
            "import sys; print('x'*200000); print('y'*200000,file=sys.stderr)",
        ],
        5,
    )
    assert len(out) == len(err) == 200001
    if sys.platform != "win32":
        assert _run([sys.executable, "-c", "import time; time.sleep(30)"], 0.1) == (
            "",
            "",
        )
