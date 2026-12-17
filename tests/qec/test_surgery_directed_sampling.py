"""Directed sampling streams, bounded prefetch and checkpoint compatibility."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

pytest.importorskip("numpy")

import numpy as np

from flagquantum.experimental import qec
from flagquantum.qec._surgery.sampling.directed_sampling import _draw_batches

pytestmark = pytest.mark.unit


def test_parallel_batches_keep_order_and_bound_prefetch() -> None:
    barrier = Barrier(2, timeout=10)
    calls = []

    def draw(n, rng):
        calls.append(n)
        barrier.wait()
        return rng.integers(1000000, size=(n, 4))

    def serial(n, rng):
        return rng.integers(1000000, size=(n, 4))

    args = (29, 5, 77, (4, 1))
    expected = list(_draw_batches(serial, *args, 1, None))
    with ThreadPoolExecutor(2) as pool:
        batches = _draw_batches(draw, *args, 2, pool)
        first = next(batches)
        assert 2 <= len(calls) <= 4
        actual = [first, *batches]
    assert len(actual) == len(expected) == 6
    np.testing.assert_array_equal(np.vstack(actual), np.vstack(expected))
    rng = np.random.default_rng(np.random.SeedSequence(77, spawn_key=(4, 1)))
    legacy = list(_draw_batches(serial, *args, 0, None))
    np.testing.assert_array_equal(np.vstack(legacy), serial(29, rng))
    keys = [(4, 1), (4, 3), (4, 0, 1), (4, 2, 1, 1), (5, 1)]
    assert len(
        {next(_draw_batches(serial, 5, 5, 77, key, 1, None)).tobytes() for key in keys}
    ) == len(keys)


def test_worker_failure() -> None:
    def fail(n, rng):
        raise RuntimeError("draw failed")

    with (
        ThreadPoolExecutor(2) as pool,
        pytest.raises(RuntimeError, match="draw failed"),
    ):
        list(_draw_batches(fail, 100, 3, 42, (5, 1), 2, pool))


def test_directed_reproducibility(tmp_path) -> None:
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(distance=7, gates=2)
    run = qec.estimate_surgery_stratified
    opts = dict(
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 32, 32, 64, 513, 1025),
        direct_five=True,
        batch_shots=63,
    )
    for bad in (True, -1, 1.5, 33):
        with pytest.raises(ValueError, match="sampling_workers"):
            run(plan, **opts, sampling_workers=bad)
    with pytest.raises(ValueError, match="sampling_workers"):
        run(plan, **dict(opts, direct_five=False), sampling_workers=2)
    for mode in ({}, {"adaptive": True}, {"target_width": 1e-30}):
        ref = run(plan, **opts, **mode, sampling_workers=1)
        assert ref.pop("sampling_workers") == 1
        assert ref["sampling_stream"] == "directed-batch-v1"
        for workers in (2, 4, 8):
            actual = run(plan, **opts, **mode, sampling_workers=workers)
            assert actual.pop("sampling_workers") == workers
            assert actual == ref
    path = tmp_path / "stages.json"
    for workers in (1, 4):
        result = run(
            plan, **opts, target_width=1e-30, sampling_workers=workers, checkpoint=path
        )
        assert result.pop("sampling_workers") == workers
        assert result == ref
    with pytest.raises(ValueError, match="incompatible"):
        run(plan, **opts, target_width=1e-30, checkpoint=path)
