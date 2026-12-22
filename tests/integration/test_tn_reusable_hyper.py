"""Exercise reusable trees and independent process reads without GPU hardware."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from benchmarks.runners.tn.slice_comparison import _contract, _workload
from flagquantum.runtime.executors.tensor_network.reusable_hyper import (
    ReusableHyperSliceOptimizer,
)
from flagquantum.simulation.tensor_network.planning import ReusableHyperOptimizer
from flagquantum.simulation.tensor_network.stages import execute_pair_steps

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("disk", [False, True])
def test_reusable_tree(tmp_path: Path, disk: bool) -> None:
    options = dict(
        max_repeats=2,
        slicing_opts={"target_slices": 2, "allow_outer": False, "seed": 7},
        reconf_opts={"maxiter": 2, "seed": 7},
    )
    optimizer = ReusableHyperOptimizer(directory=tmp_path if disk else None, **options)
    args = (("ab", "bc", "cd", "de"), "ae", dict.fromkeys("abcde", 2))
    tree = optimizer.search(*args)
    assert not optimizer.cache_hit and tree.nslices == 2
    stats = tree.contract_stats()
    path = tree.get_path()
    tree.sliced_inds.clear()
    with patch(
        "flagquantum.simulation.tensor_network.planning.HyperOptimizer.search",
        side_effect=AssertionError,
    ):
        again = optimizer.search(
            ("pq", "qr", "rs", "st"), "pt", dict.fromkeys("pqrst", 2)
        )
        assert optimizer.cache_hit and again.nslices == 2
        assert again.contract_stats() == stats and set(again.sliced_inds) <= set("qrs")
        assert optimizer(*args) == path
    if disk:
        reader = ReusableHyperOptimizer(directory=tmp_path, cache_only=True, **options)
        assert reader(*args) == path
        with pytest.raises(KeyError):
            reader(args[0], "ea", args[2])


def _worker(directory: Path) -> tuple[bool, int]:
    p = _workload(6, torch.device("cpu"))
    result, hit = ReusableHyperSliceOptimizer(directory).search(
        p.nodes, p.output_labels, world_size=2, max_repeats=2
    )
    return hit, result.plan.total_estimated_cost


def test_concurrent_cold_search(tmp_path: Path) -> None:
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        a, b = pool.map(_worker, [tmp_path, tmp_path])
    assert a[0] != b[0] and a[1] == b[1]
    assert len(list(tmp_path.rglob("*.json"))) == 1


def test_rebind_and_repair(tmp_path: Path) -> None:
    p = _workload(6, torch.device("cpu"))
    opts = dict(world_size=2, max_repeats=2)
    cache = ReusableHyperSliceOptimizer(tmp_path)
    original, hit = cache.search(p.nodes, p.output_labels, **opts)
    assert not hit
    nodes = tuple(
        replace(n, tensor=n.tensor * 0.9) if n.name == "0:ry" else n for n in p.nodes
    )
    reader = ReusableHyperSliceOptimizer(tmp_path)
    restored, hit = reader.search(nodes, p.output_labels, cache_only=True, **opts)
    assert hit and restored == original
    (cut,) = restored.plan.sliced_labels
    actual = _contract(
        replace(p, nodes=nodes), restored.plan, [{cut: 0}, {cut: 1}], False
    )
    expected = execute_pair_steps(nodes, p.output_labels, p.quality_greedy_path())
    torch.testing.assert_close(actual, expected)
    for change in (
        dict(seed=3),
        dict(world_size=4),
        dict(max_time=0.5),
        dict(max_repeats=1),
        dict(max_slices=8),
    ):
        with pytest.raises(KeyError):
            reader.search(nodes, p.output_labels, cache_only=True, **(opts | change))
    file = next(tmp_path.rglob("*.json"))
    file.write_text("{}", encoding="utf-8")
    with pytest.raises(KeyError):
        reader.search(nodes, p.output_labels, cache_only=True, **opts)
    assert not cache.search(nodes, p.output_labels, **opts)[1]
    assert cache.search(nodes, p.output_labels, **opts)[1]
    assert not cache.search(nodes, p.output_labels, overwrite=True, **opts)[1]


def test_cache_rejects_stale_layout_and_damaged_cost(tmp_path: Path) -> None:
    import json

    p = _workload(5, torch.device("cpu"))
    cache = ReusableHyperSliceOptimizer(tmp_path)
    old, _ = cache.search(p.nodes, p.output_labels, world_size=2, max_repeats=1)
    for nodes, outputs in (
        (p.nodes, p.output_labels[::-1]),
        (p.nodes[::-1], p.output_labels),
        (
            tuple(replace(n, tensor=n.tensor.to(torch.complex128)) for n in p.nodes),
            p.output_labels,
        ),
    ):
        with pytest.raises(KeyError):
            cache.search(nodes, outputs, world_size=2, max_repeats=1, cache_only=True)
    path = next(tmp_path.rglob("*.json"))
    record = json.loads(path.read_text())
    record["payload"]["slicing"]["total_estimated_cost"] = 0
    path.write_text(json.dumps(record))
    repaired, hit = cache.search(p.nodes, p.output_labels, world_size=2, max_repeats=1)
    assert not hit and repaired.plan == old.plan


@pytest.mark.parametrize("disk", [False, True])
def test_improved_compares_with_incumbent_under_lock(
    tmp_path: Path, disk: bool
) -> None:
    from flagquantum.simulation.tensor_network.planning import ContractionTree

    args = (("ab", "bc", "cd"), "ad", dict(a=2, b=40, c=2, d=40))

    def make(first: int):
        return ContractionTree.from_path(*args, path=[(first, first + 1), (0, 1)])

    opts = dict(directory=tmp_path if disk else None, max_repeats=1)
    opt = ReusableHyperOptimizer(**opts, overwrite="improved")
    with patch(
        "flagquantum.simulation.tensor_network.planning.HyperOptimizer.search",
        side_effect=[make(i) for i in (1, 0, 0, 1)],
    ):
        for cost, retained in ((6400, False), (320, False), (320, True), (320, True)):
            assert opt.search(*args).total_flops() == cost
            assert opt.cache_hit is retained
    if disk:
        assert (
            ReusableHyperOptimizer(**opts, cache_only=True).search(*args).total_flops()
            == 320
        )
    with pytest.raises(ValueError, match="overwrite"):
        ReusableHyperOptimizer(overwrite="unknown")


def test_auto_thread_isolation_and_uncached_networks() -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from flagquantum.simulation.tensor_network.planning import (
        AutoHQOptimizer,
        AutoOptimizer,
        find_path,
    )

    barrier = Barrier(2)
    small = (("ab", "bc", "cd"), "ad", dict.fromkeys("abcd", 2))
    larger = (("ab", "bc", "cd", "de", "ef"), "af", dict.fromkeys("abcdef", 2))
    opt = AutoHQOptimizer(optimal_cutoff=0, max_repeats=2)

    def run(args):
        tree = opt.search(*args)
        assert tree.is_complete()
        worker = opt._get_optimizer_hyper_threadsafe()
        assert not worker.cache_hit
        barrier.wait(timeout=10)
        assert opt(*args) == tree.get_path() and worker.cache_hit
        return worker

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(run, (small, larger))
    assert a is not b
    uncached = AutoOptimizer(optimal_cutoff=0, cache=False, max_repeats=2)
    for args in (small, larger, small):
        assert len(uncached(*args)) == len(args[0]) - 1
    assert len(find_path(*small, optimize="auto-hq")) == 2
