"""Default search configuration, progress, presets and trial reports."""

import math

import pytest

from flagquantum.simulation.tensor_network import planning as tn
from flagquantum.simulation.tensor_network.array_examples import rand_equation
from flagquantum.simulation.tensor_network.planning import hyper_defaults

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "options",
    [
        {},
        dict(methods=["greedy"], reconf_opts={}),
        dict(slicing_opts={"target_slices": 2}),
        dict(reconf_opts=None),
    ],
)
def test_defaults(options):
    ctg = pytest.importorskip("cotengra")
    ref = ctg.HyperOptimizer(max_repeats=3, parallel=False, **options)
    opt = tn.HyperOptimizer(max_repeats=3, parallel=False, **options)
    assert list(opt._methods) == list(ref._methods)
    assert type(opt._optimizer).__name__ == type(ref._optimizer).__name__
    for attr in (
        "slicing_opts",
        "reconf_opts",
        "slicing_reconf_opts",
        "simulated_annealing_opts",
    ):
        assert getattr(opt, attr) == getattr(ref, attr)
    q = rand_equation(9, 3, seed=193)
    tree = opt.search(q.inputs, q.output, q.size_dict)
    assert tree.is_complete() and len(opt.scores) == 3
    if "slicing_opts" in options:
        assert tree.nslices >= 2


@pytest.mark.ftqc_reference
def test_uniform_progress_and_tables(capsys):
    pytest.importorskip("tqdm")
    pytest.importorskip("pandas")
    opt = tn.UniformOptimizer(
        methods=["greedy"],
        max_repeats=3,
        parallel=False,
        progbar=True,
        optlib_opts={"seed": 3},
    )
    q = rand_equation(8, 3, seed=23)
    opt.search(q.inputs, q.output, q.size_dict)
    assert "3/3" in capsys.readouterr().err
    table = opt.to_df()
    assert list(table["flops"]) == list(map(math.log10, opt.costs_flops))
    assert list(opt.to_dfs_parametrized()["greedy"]["score"]) == sorted(opt.scores)


@pytest.mark.parametrize(
    "name", ["hyper", "hyper-256", "hyper-greedy", "hyper-labels", "hyper-compressed"]
)
def test_presets(name):
    q = rand_equation(10, 3, seed=66)
    opts = dict(parallel=False, optlib="random", max_repeats=2)
    tree = tn.find_tree(q.inputs, q.output, q.size_dict, optimize=name, **opts)
    assert tree.is_complete()
    assert isinstance(tree, tn.ContractionTreeCompressed) == (
        name == "hyper-compressed"
    )
    assert (
        len(tn.find_path(q.inputs, q.output, q.size_dict, optimize=name, **opts)) == 9
    )


def test_default_selection_without_optional_packages(monkeypatch):
    monkeypatch.setattr(hyper_defaults.importlib.util, "find_spec", lambda name: None)
    assert hyper_defaults.get_default_optlib.__wrapped__() == "sbplx"
    assert hyper_defaults.get_default_optlib_eco.__wrapped__() == "sses"
    with pytest.warns(UserWarning, match="kahypar"):
        assert hyper_defaults.get_default_hq_methods.__wrapped__() == (
            "greedy",
            "labels",
        )
