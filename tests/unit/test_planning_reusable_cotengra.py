"""Reuse parity, layout, cache ownership, projections and thread isolation."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from flagquantum.simulation.tensor_network import planning as tn

pytestmark = pytest.mark.unit

ARGS = (("ab", "bc", "cd"), "ad", dict(a=2, b=40, c=2, d=40))


@pytest.mark.parametrize("method", ["a", "b"])
@pytest.mark.parametrize("split", [False, True])
def test_hash_and_cache_query(method, split, tmp_path):
    ctg = pytest.importorskip("cotengra")
    opts = dict(hash_method=method, directory_split=split, max_repeats=3)
    ref = ctg.ReusableHyperOptimizer(**opts)
    opt = tn.ReusableHyperOptimizer(directory=tmp_path, **opts)
    assert opt.hash_query(*ARGS) == ref.hash_query(*ARGS)
    assert opt.auto_hash_path_relevant_opts() == ref.auto_hash_path_relevant_opts()
    assert tn.hash_contraction(*ARGS, method=method) == ctg.hash_contraction(
        *ARGS, method=method
    )
    assert opt.last_opt is None
    tree = opt.search(*ARGS)
    assert opt.last_opt is not None
    assert not opt.hash_query(*ARGS)[1]
    reader = tn.ReusableHyperOptimizer(
        directory=tmp_path, hash_method=method, max_repeats=3, cache_only=True
    )
    assert reader.directory_split == split
    assert reader(*ARGS) == tree.get_path()
    assert reader.last_opt is None


def test_manual_update_and_projection():
    opt = tn.ReusableHyperOptimizer(cache_only=True)
    a = tn.ContractionTree.from_path(*ARGS, path=[(0, 1), (0, 1)])
    b = tn.ContractionTree.from_path(*ARGS, path=[(1, 2), (0, 1)])
    opt.update_from_tree(b)
    opt.update_from_tree(a, overwrite=False)
    assert opt(*ARGS) == b.get_path()
    opt.update_from_tree(a)
    opt.update_from_tree(b)
    assert opt(*ARGS) == a.get_path()
    b.remove_ind_("c", project=1)
    opt.update_from_tree(b, overwrite=True)
    assert opt.search(*ARGS).sliced_inds["c"].project == 1


@pytest.mark.parametrize(
    "optimizer",
    [
        tn.ReusableHyperOptimizer,
        tn.ReusableRandomGreedyOptimizer,
        tn.ReusableHyperCompressedOptimizer,
    ],
)
def test_reusable_families(tmp_path, optimizer):
    opts = dict(max_repeats=2, directory=tmp_path)
    if optimizer is tn.ReusableHyperCompressedOptimizer:
        opts.update(chi=5, methods="greedy-span")
    writer = optimizer(**opts)
    first = writer.search(*ARGS)
    reader = optimizer(**opts, cache_only=True)
    second = reader.search(*ARGS)
    assert first.get_path() == second.get_path()
    assert first.total_flops() == second.total_flops()
    if optimizer is tn.ReusableHyperCompressedOptimizer:
        assert isinstance(second, tn.ContractionTreeCompressed)
        assert second.get_default_chi() == 5
    other = tn.ReusableHyperOptimizer(directory=tmp_path, max_repeats=4)
    other(*ARGS)
    keep = tmp_path / "other.json"
    keep.write_text("{}", encoding="utf8")
    writer.cleanup()
    assert writer.hash_query(*ARGS)[1]
    assert not other.hash_query(*ARGS)[1]
    assert keep.exists()


def test_worker_isolation():
    opt = tn.ReusableRandomGreedyOptimizer(max_repeats=2, seed=1)
    barrier = Barrier(2)

    def run(i):
        args = (*ARGS[:2], dict(ARGS[2], a=i))
        opt(*args)
        barrier.wait(timeout=5)
        assert not opt.cache_hit
        return opt.last_opt

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(run, (2, 3))
    assert a is not b
    assert opt.last_opt is None


def test_dimension_binding_for_incidence_hash():
    x = (("a", "ab", "b"), (), dict(a=2, b=4))
    y = (("b", "ab", "a"), (), dict(a=2, b=4))
    assert tn.hash_contraction(*x, method="b") == tn.hash_contraction(*y, method="b")
    opt = tn.ReusableHyperOptimizer(hash_method="b", max_repeats=1)
    opt(*x)
    assert opt.hash_query(*y)[1]
