"""Multi-configuration costs, shared execution and independent cache keys."""

import itertools

import pytest

from flagquantum.simulation.tensor_network import planning as tn

pytestmark = pytest.mark.unit

PROBLEM = (("ab", "bc", "cd", "de"), "ae", dict(a=2, b=3, c=2, d=4, e=3))
PATH = ((0, 1), (0, 1), (0, 1))
CONFIGS = [dict(a=i, e=j) for i, j in itertools.product(range(2), range(3))]


@pytest.mark.parametrize(
    "name", ["MultiObjectiveDense", "MultiObjectiveLinear", "MultiObjectiveUniform"]
)
def test_stats(name):
    ctg = pytest.importorskip("cotengra")
    ref = ctg.ContractionTreeMulti.from_path(
        *PROBLEM, path=PATH, sliced_inds="ae", objective=getattr(ctg.scoring, name)(6)
    )
    tree = tn.ContractionTreeMulti.from_path(
        *PROBLEM, path=PATH, sliced_inds="ae", objective=getattr(tn, name)(6)
    )
    for node in tree.info:
        assert tree.get_node_var_inds(node) == ref.get_node_var_inds(node)
        assert tree.get_node_is_bright(node) == ref.get_node_is_bright(node)
        assert tree.get_node_mult(node) == pytest.approx(ref.get_node_mult(node))
        assert tree.get_node_cache_mult(node, "ea") == pytest.approx(
            ref.get_node_cache_mult(node, "ea")
        )
    assert tree.total_flops() == pytest.approx(ref.total_flops())
    assert tree.peak_size() == pytest.approx(ref.peak_size())
    assert tree.exact_multi_stats(CONFIGS) == ref.exact_multi_stats(CONFIGS)
    tree.reorder_sliced_inds()
    ref.reorder_sliced_inds()
    assert list(tree.sliced_inds) == list(ref.sliced_inds)
    assert tree.copy().peak_size() == tree.peak_size()


@pytest.mark.ftqc_reference
def test_shared_intermediates(monkeypatch):
    pytest.importorskip("autoray")
    np = pytest.importorskip("numpy")
    from flagquantum.simulation.tensor_network import array_ops

    tree = tn.ContractionTreeMulti.from_path(*PROBLEM, path=PATH, sliced_inds="ae")
    rng = np.random.default_rng(19)
    arrays = [rng.normal(size=s) for s in tree.get_shapes()]
    expected = np.einsum("ab,bc,cd,de->ae", *arrays)
    calls = []
    original = array_ops.einsum

    def counted(eq, *args, **kwargs):
        calls.append(eq)
        return original(eq, *args, **kwargs)

    monkeypatch.setattr(array_ops, "einsum", counted)
    configs = CONFIGS + [CONFIGS[1], CONFIGS[2]]
    values = list(tree.contract_configs(arrays, configs))
    np.testing.assert_allclose(values, [expected[c["a"], c["e"]] for c in configs])
    assert len(calls) == 2 + 3 + 6
    assert tree.exact_multi_stats(configs)["flops"] == tree.total_flops()
    assert tree.exact_multi_stats([])["flops"] == 0
    with pytest.raises(IndexError):
        tree.exact_multi_stats([dict(a=3, e=0)])


@pytest.mark.ftqc_reference
def test_multi_search_and_reuse(tmp_path):
    pytest.importorskip("autoray")
    np = pytest.importorskip("numpy")
    options = dict(
        varmults="ae",
        numconfigs=6,
        methods="greedy",
        optlib="random",
        parallel=False,
        max_repeats=4,
        on_trial_error="raise",
    )
    opt = tn.HyperMultiOptimizer(**options)
    tree = opt.search(*PROBLEM)
    assert isinstance(tree, tn.ContractionTreeMulti)
    assert tree.total_flops() in opt.costs_flops
    arrays = [np.ones(shape) for shape in tree.get_shapes()]
    for only in (False, True):
        reusable = tn.ReusableHyperMultiOptimizer(
            directory=tmp_path, cache_only=only, **options
        )
        restored = reusable.search(*PROBLEM)
        assert reusable.cache_hit == only
        assert isinstance(restored, tn.ContractionTreeMulti)
        assert tuple(restored.sliced_inds) == ("a", "e")
        np.testing.assert_allclose(list(restored.contract_configs(arrays, CONFIGS)), 24)


@pytest.mark.ftqc_reference
def test_inner_variable_and_trace():
    pytest.importorskip("autoray")
    np = pytest.importorskip("numpy")
    arrays = [np.arange(18.0).reshape(2, 3, 3), np.arange(8.0).reshape(2, 4)]
    tree = tn.ContractionTreeMulti.from_path(
        ("abb", "ac"), "c", dict(a=2, b=3, c=4), sliced_inds="a", path=((0, 1),)
    )
    results = list(tree.contract_configs(arrays, [{"a": 0}, {"a": 1}]))
    np.testing.assert_allclose(results, np.einsum("abb,ac->ac", *arrays))


@pytest.mark.ftqc_reference
def test_unary_and_complete_equation():
    pytest.importorskip("autoray")
    np = pytest.importorskip("numpy")
    x = np.arange(6.0).reshape((2, 3))
    t = tn.ContractionTreeMulti.from_path(
        ("ab",), "b", dict(a=2, b=3), path=(), sliced_inds="a"
    )
    np.testing.assert_allclose(
        list(t.contract_configs([x], [dict(a=1), dict(a=0)])), x[::-1]
    )
    tree = tn.ContractionTreeMulti.from_path(
        *PROBLEM, path=PATH, sliced_inds="ae", track_cache=True
    )
    assert tree._cache_est == tree.peak_size()
    arrays = [np.ones(shape) for shape in tree.get_shapes()]
    np.testing.assert_allclose(
        tree.contract(arrays), np.einsum("ab,bc,cd,de->ae", *arrays)
    )
