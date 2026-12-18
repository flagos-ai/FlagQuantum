"""Directed batch ownership and deterministic reduction across local devices."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")

import numpy as np
import torch

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.accelerators.multi_device import (
    _DeviceGroup,
    _validate_devices,
    _Worker,
)

pytestmark = pytest.mark.unit


def test_device_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    _validate_devices((1, 0))
    for invalid in ((), (True,), (-1,), (0, 0), (1.0,), [0]):
        with pytest.raises(ValueError, match="decoder_devices"):
            _validate_devices(invalid)
    with pytest.raises(CapabilityError):
        _validate_devices((2,))


@pytest.mark.parametrize("pipeline", [False, True])
def test_batch_ownership(monkeypatch: pytest.MonkeyPatch, pipeline: bool) -> None:
    monkeypatch.setattr(torch.cuda, "device", lambda index: nullcontext())
    received = [[], []]

    def fake(i):
        matcher = SimpleNamespace(device=f"cuda:{i}", records=0, fallback=0)

        def submit(data, **kwargs):
            received[i].extend(data[:, 0].tolist())
            matcher.records += len(data)
            return lambda: (np.zeros((len(data), 2), dtype=np.uint8), 0)

        matcher.submit = submit
        return matcher

    with (
        ThreadPoolExecutor(1) as a,
        ThreadPoolExecutor(1) as b,
        ThreadPoolExecutor(1) as pool,
    ):
        group = _DeviceGroup(
            [_Worker(fake(0), a), _Worker(fake(1), b)], pool, 1, pipeline
        )

        def lookup(ids):
            return np.column_stack((ids, (ids % 2) * 2)).astype(np.uint8)

        chunks = [np.arange(i, min(i + 3, 13))[:, None] for i in range(0, 13, 3)]
        assert group.count(chunks[:3], lookup, 0) == 4
        assert group.count(chunks[3:], lookup, 1) == 2
        assert received == [[0, 1, 2, 6, 7, 8, 12], [3, 4, 5, 9, 10, 11]]
        info = group.summary()
        assert info["decoder_records"] == 13
        distribution = info["decoder_distribution"]
        assert distribution["world_size"] == 1
        assert distribution["distribution_semantics"] == "data_parallel_replicated"
        assert not distribution["scalability_claim_allowed"]
        assert [s["records"] for s in distribution["shards"]] == [7, 6]

        def fail(ids):
            raise RuntimeError("worker failure")

        with pytest.raises(RuntimeError, match="worker failure"):
            group.count(chunks, fail, 0)


@pytest.mark.gpu
@pytest.mark.distributed_accel
@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("workers", [0, 4])
def test_two_device_estimate(pipeline: bool, workers: int) -> None:
    if torch.cuda.device_count() < 2 or os.getenv("TRITON_INTERPRET") == "1":
        pytest.skip("requires two CUDA devices")
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.experimental import qec
    from tests.qec.test_surgery_checkpoint import _plan

    plan = _plan(distance=7, gates=2)
    opts = dict(
        expected="1",
        noise=1e-6,
        matching_backend="native",
        direct_five=True,
        batch_shots=127,
        shots_by_order=(1, 32, 32, 64, 257, 1025),
        decoder_workers=2,
    )
    run = qec.estimate_surgery_stratified
    cpu = run(plan, **opts, sampling_workers=int(bool(workers)))
    initial = torch.cuda.current_device()
    result = run(
        plan,
        **opts,
        decoder_device="cuda",
        decoder_devices=(1, 0),
        sampling_workers=workers,
        decoder_pipeline=pipeline,
    )
    assert torch.cuda.current_device() == initial
    assert result.pop("decoder_device") == "cuda"
    assert result.pop("decoder_pipeline") == pipeline
    assert result.pop("decoder_records") == 1282
    retries = result.pop("decoder_fallback_records")
    shards = result.pop("decoder_distribution")["shards"]
    assert [s["device"] for s in shards] == ["cuda:1", "cuda:0"]
    assert all(s["records"] > 0 for s in shards)
    assert sum(s["records"] for s in shards) == 1282
    assert sum(s["fallback_records"] for s in shards) == retries
    if workers:
        assert result.pop("sampling_workers") == workers
        assert cpu.pop("sampling_workers") == 1
    assert result == cpu


def test_cpu_retries_share_topology_per_group(monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Barrier

    from flagquantum.qec._surgery.accelerators.matching import _TritonReplay
    from flagquantum.qec._surgery.accelerators.multi_device import _device_group
    from flagquantum.qec._surgery.decoding.stream import _WindowCache
    from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    graph = DecodingGraph(8, 1, (DecodingGraphEdge((0, 8), 0.1, (0,)),))
    program = SimpleNamespace(cache=_WindowCache(graph), detector_widths=(8,))
    monkeypatch.setattr(torch.cuda, "device", lambda index: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(synchronize=lambda: None)
    )
    monkeypatch.setattr(_TritonReplay, "_prepare", lambda self: torch.device("cpu"))
    events = np.array([[1], [0]], dtype=np.uint8)
    gate = Barrier(2, timeout=10)

    def retry(lanes):
        a, b = (lane.matcher for lane in lanes)
        assert a.cache is b.cache and a.cache is not program.cache
        assert a.cache.edges is program.cache.edges
        assert a.cache.local.native is None
        assert a._retry(events).tolist() == [[1], [0]]
        handle = a.cache.local.native
        gate.wait()
        assert b._retry(events[::-1].copy()).tolist() == [[0], [1]]
        assert b.cache.local.native is handle
        return handle

    with ThreadPoolExecutor(2) as pool:
        for _ in range(2):
            with _device_group((0, 1), graph, program, 2, 1, pool, 2, True) as group:
                assert group is not None
                tasks = [pool.submit(retry, group.lanes) for _ in range(2)]
                assert tasks[0].result() is not tasks[1].result()
    assert program.cache.local.native is None


def test_subgroup_queues_advance_independently(monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Event

    monkeypatch.setattr(torch.cuda, "device", lambda index: nullcontext())
    advanced = Event()
    seen = [[], []]

    def sampler(device):
        def draw(size, seed, key, index):
            seen[device].append((key, index, size))
            if key == (4, 1) and index == 0:
                assert advanced.wait(5)
            if key == (5, 1):
                advanced.set()
            return size

        return SimpleNamespace(draw_batch=draw)

    def submit(size, baseline, **kwargs):
        return lambda: size

    with (
        ThreadPoolExecutor(1) as a,
        ThreadPoolExecutor(1) as b,
        ThreadPoolExecutor(1) as retries,
    ):
        lanes = [
            _Worker(SimpleNamespace(device=i, submit_count=submit), executor)
            for i, executor in enumerate((a, b))
        ]
        group = _DeviceGroup(lanes, retries, 1, True)
        samplers = {i: sampler(i) for i in range(2)}
        first = group.submit_device(samplers, 5, 2, 7, (4, 1), 0)
        second = group.submit_device(samplers, 3, 2, 7, (5, 1), 0)
        assert (first(), second()) == (5, 3)
    assert seen == [
        [((4, 1), 0, 2), ((4, 1), 2, 1), ((5, 1), 1, 1)],
        [((4, 1), 1, 2), ((5, 1), 0, 2)],
    ]
