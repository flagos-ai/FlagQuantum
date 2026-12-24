"""Parallel trial dispatch with caller-owned pools and isolated randomness."""

import random
from concurrent.futures import Future, ThreadPoolExecutor

import pytest

from flagquantum.simulation.tensor_network import planning as tn
from flagquantum.simulation.tensor_network.array_examples import rand_equation

pytestmark = pytest.mark.unit

q = rand_equation(10, 3, seed=875)
problem = (q.inputs, q.output, q.size_dict)
options = dict(
    methods=["greedy", "random-greedy"],
    optlib="random",
    optlib_opts={"seed": 42},
    max_repeats=12,
    reconf_opts=None,
    on_trial_error="raise",
)


@pytest.mark.parametrize(
    "factory", [tn.HyperOptimizer, tn.ReusableHyperOptimizer, tn.AutoOptimizer]
)
def test_caller_pool(factory):
    state = random.getstate()
    with ThreadPoolExecutor(max_workers=2) as pool:
        kwargs = {"optimal_cutoff": 0} if factory is tn.AutoOptimizer else {}
        opt = factory(parallel=pool, **options, **kwargs)
        tree = opt.search(*problem)
        assert tree.is_complete()
        if factory is tn.ReusableHyperOptimizer:
            assert opt.last_opt._pool is pool
            assert tree.get_path() == opt.search(*problem).get_path()
            assert opt.cache_hit
        assert pool.submit(sum, [2, 3]).result() == 5
    assert random.getstate() == state


def test_completion_order_and_early_stop():
    class Pool:
        _max_workers = 2

        def __init__(self):
            self.futures = []

        def submit(self, fn, *args, **kwargs):
            future = Future()
            self.futures.append(future)
            if len(self.futures) == 2:
                future.set_result(fn(*args, **kwargs))
            elif len(self.futures) > 6:
                pytest.fail("queued past the dispatch bound")
            return future

    pool = Pool()
    opt = tn.HyperOptimizer(parallel=pool, **options, max_time=0)
    assert opt.search(*problem).is_complete()
    assert len(opt.scores) == 1 and len(pool.futures) == opt.pre_dispatch
    assert all(f.cancelled() for i, f in enumerate(pool.futures) if i != 1)


def test_thread_backend_records_every_trial():
    opt = tn.HyperOptimizer(parallel="threads", **options)
    assert opt.search(*problem).is_complete()
    assert len(opt.scores) == 12
    opt.parallel = False
    assert opt._pool is None and opt._nworkers == 1
    assert opt.search(*problem).is_complete()
    assert len(opt.scores) == 24


def test_cached_process_pool_serializes_spawn_initialization(monkeypatch):
    import concurrent.futures
    import threading
    import time

    from flagquantum.simulation.tensor_network.planning import (
        parallel as parallel_module,
    )

    created = []
    started = threading.Event()
    release = threading.Event()

    class FakeExecutor:
        def __init__(self, max_workers=None, mp_context=None):
            created.append((max_workers, mp_context))
            started.set()
            assert release.wait(timeout=5)

        def shutdown(self):
            pass

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", FakeExecutor)
    handler = parallel_module.CachedProcessPoolExecutor()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(handler, 1)
            assert started.wait(timeout=5)
            second = pool.submit(handler, 1)
            time.sleep(0.05)
            release.set()
            assert first.result(timeout=5) is second.result(timeout=5)
        assert len(created) == 1
        assert created[0][0] == 1
        assert created[0][1].get_start_method() == "spawn"
    finally:
        handler.shutdown()
