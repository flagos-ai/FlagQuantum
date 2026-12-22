"""Check both sides of the optional opt_einsum path protocol."""

import pytest

from flagquantum.simulation.tensor_network import planning as p

pytestmark = pytest.mark.unit

EQ = "ab,bc,cd,de->ae"
SHAPES = ((2, 3), (3, 4), (4, 5), (5, 6))


@pytest.mark.parametrize(
    "factory",
    [
        p.GreedyOptimizer,
        p.OptimalOptimizer,
        p.AutoOptimizer,
        p.RandomOptimizer,
        p.RandomGreedyOptimizer,
        p.HyperOptimizer,
        p.ReusableHyperOptimizer,
    ],
)
@pytest.mark.ftqc_reference
def test_optimizer_and_path_info(factory):
    oe = pytest.importorskip("opt_einsum")
    np = pytest.importorskip("numpy")
    opts = {}
    if factory in (p.HyperOptimizer, p.ReusableHyperOptimizer):
        opts = dict(methods=["greedy"], max_repeats=2, parallel=False, optlib="random")
    opt = factory(**opts)
    assert isinstance(opt, oe.paths.PathOptimizer)
    path, info = oe.contract_path(EQ, *SHAPES, shapes=True, optimize=opt)
    assert len(path) == 3
    rng = np.random.default_rng(6)
    arrays = [rng.random(s) for s in SHAPES]
    np.testing.assert_allclose(
        oe.contract(EQ, *arrays, optimize=factory(**opts)), np.einsum(EQ, *arrays)
    )
    tree = p.ContractionTree.from_info(info)
    options = dict(allow_outer=False, target_slices=2, seed=5)
    finder = p.SliceFinder(tree_or_info=info, **options)
    assert finder.info is info
    cut, cost = finder.search(max_repeats=4)
    other, expected = p.SliceFinder(tree=tree, **options).search(max_repeats=4)
    assert cut == other and cut.isdisjoint("ae")
    assert cost.to_dict() == expected.to_dict()
    assert p.ContractionCosts.from_info(info).to_dict() == finder.cost0.to_dict()
    assert (
        p.ContractionCosts.from_contraction_tree(tree, nslices=2).total_flops
        == 2 * finder.cost0.flops
    )


@pytest.mark.ftqc_reference
def test_upstream_pathinfo_slicing():
    oe = pytest.importorskip("opt_einsum")
    ref = pytest.importorskip("cotengra")
    if ref.__version__ != "0.8.3":
        pytest.skip("requires cotengra 0.8.3")
    _, info = oe.contract_path(EQ, *SHAPES, shapes=True, optimize="greedy")
    for outer in (True, False, "only"):
        opts = dict(tree_or_info=info, target_slices=2, allow_outer=outer, seed=13)
        cut, cost = p.SliceFinder(**opts).search(max_repeats=4)
        other, expected = ref.SliceFinder(**opts).search(max_repeats=4)
        assert cut == other
        assert repr(cost) == repr(expected)


def test_partial_path_keyword():
    path = [[0], [1, 3]]
    ssa = p.linear_to_ssa(path, N=5)
    assert p.ssa_to_linear(ssa, N=5) == path
    with pytest.raises(ValueError, match="disagree"):
        p.linear_to_ssa(path, n_inputs=4, N=5)
