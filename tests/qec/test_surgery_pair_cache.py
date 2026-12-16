"""Reuse immutable matching tables without sharing live decoder state."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest
import torch

from flagquantum.experimental import qec
from flagquantum.qec._surgery import accelerator, cache, cache_state
from flagquantum.qec._surgery.pair_cache import _DeviceTables, _PairCache, _TableKey
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

pytestmark = pytest.mark.unit


def _key() -> _TableKey:
    graph = DecodingGraph(8, 1, (DecodingGraphEdge((0, 8), 0.1, (0,)),))
    return _TableKey(graph, (8,), 2, 1, torch.device("cuda:0"))


def _value() -> _DeviceTables:
    return _DeviceTables(
        torch.zeros(3, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), 128
    )


def test_key_and_lru() -> None:
    store = _PairCache(limit=2, budget=32)
    a = _key()
    b = replace(a, device=torch.device("cuda:1"))
    first = store.get(a, _value)
    second = store.get(b, _value)
    assert store.get(_key(), _value) is first
    for other in (
        replace(a, device=torch.device("mps:0")),
        replace(a, window=3),
        replace(a, window=3, commit=2),
        replace(a, widths=(4, 4)),
        replace(a, graph=DecodingGraph(8, 1, (DecodingGraphEdge((0, 8), 0.2, (0,)),))),
        replace(a, graph=DecodingGraph(8, 1, (DecodingGraphEdge((0, 8), 0.1),))),
    ):
        assert store.get(other, _value) is not first
        assert store.get(a, _value) is first
    assert store.get(b, _value) is not second
    info = store.info()
    assert info["entries"] == 2 and info["bytes"] == 32
    assert info["evictions"] == 7
    small = _PairCache(budget=15)
    assert small.get(a, _value) is not small.get(a, _value)
    assert small.info()["bytes"] == 0


def test_failed_build_and_byte_eviction() -> None:
    store = _PairCache(limit=4, budget=24)

    def fail() -> _DeviceTables:
        raise RuntimeError("failed before upload")

    with pytest.raises(RuntimeError, match="failed before upload"):
        store.get(_key(), fail)
    assert store.info()["pending"] == store.info()["entries"] == 0
    original = store.get(_key(), _value)
    store.get(replace(_key(), window=4), _value)
    assert store.info()["entries"] == 1
    assert store.info()["bytes"] == 16
    assert store.get(_key(), _value) is not original


@pytest.mark.parametrize("fail", [True, False])
def test_invalidation_during_build(fail: bool) -> None:
    store = _PairCache()
    key = _key()
    started, release = Event(), Event()

    def build() -> _DeviceTables:
        started.set()
        assert release.wait(10)
        if fail:
            raise RuntimeError("upload failed")
        return _value()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(store.get, key, build)
        try:
            assert started.wait(5)
            other = pool.submit(store.get, key, _value)
            stop = monotonic() + 5
            while not store.info()["waits"] and monotonic() < stop:
                sleep(0.001)
            assert store.info()["waits"] == 1
            assert store.clear() == 0
            fresh = store.get(key, _value)
        finally:
            release.set()
        if fail:
            for task in (first, other):
                with pytest.raises(RuntimeError, match="upload failed"):
                    task.result()
        else:
            assert first.result() is other.result() and first.result() is not fresh
    assert store.get(key, _value) is fresh
    assert store.info()["pending"] == 0
    assert store.info()["entries"] == 1


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_cross_replay_reuse_and_release(
    device: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from flagquantum.qec._surgery.metal import _MetalReplay

    if device == "mps" and (
        not torch.backends.mps.is_available()
        or not hasattr(torch.mps, "compile_shader")
    ):
        pytest.skip("requires Metal")

    class HostReplay(accelerator._TritonReplay):
        def _prepare(self) -> torch.device:
            return torch.device("cpu")

    replay = HostReplay if device == "cpu" else _MetalReplay
    store = _PairCache()
    monkeypatch.setattr(accelerator, "_pair_tables", store)
    monkeypatch.setattr(cache, "_pair_tables", store)
    monkeypatch.setenv("FQ_SURGERY_CACHE_DIR", str(tmp_path))
    first = replay(_key().graph, (8,), 2, 1)
    first.records = 13
    second = replay(_key().graph, (8,), 2, 1)
    assert first.pairs is second.pairs and first.plan is second.plan
    assert first.cache is not second.cache and second.records == 0
    info = qec.surgery_cache_info()
    assert info["accelerator_tables"]["hits"] == 1
    assert info["accelerator_tables"]["bytes"] == first.pairs.nbytes + first.plan.nbytes
    qec.invalidate_surgery_cache(version="other")
    assert replay(_key().graph, (8,), 2, 1).pairs is first.pairs
    cache_state.rotate(tmp_path, info["version"])
    assert replay(_key().graph, (8,), 2, 1).pairs is not first.pairs
    qec.invalidate_surgery_cache(version=info["version"])
    assert qec.surgery_cache_info()["accelerator_tables"]["entries"] == 0
    assert not torch.equal(first.plan, torch.zeros_like(first.plan))


def test_count_mask_is_charged_to_matching_table_budget() -> None:
    tables = replace(_value(), count_mask=torch.ones(2, dtype=torch.uint8))
    assert tables.size == 18
    assert replace(tables, retry_mask=bytes(2)).size == 20
    sources = torch.ones(4, dtype=torch.int32)
    nested = replace(
        _value(),
        sources=torch.ones(2, dtype=torch.int32),
        other=_value(),
    )
    split = replace(tables, sources=sources, other=nested)
    assert split.size == tables.size + sources.nbytes + nested.size
    store = _PairCache(budget=17)
    assert store.get(_key(), lambda: tables) is tables
    assert store.info()["bytes"] == 0


def test_decision_table_retention_and_generation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from flagquantum.qec._surgery.byte_cache import _ByteCache

    store: _ByteCache[_DeviceTables] = _ByteCache(limit=3, budget=2 * _value().size)
    monkeypatch.setattr(cache, "_decision_tables", store)
    monkeypatch.setenv("FQ_SURGERY_CACHE_DIR", str(tmp_path))
    first = store.get("first", _value)
    store.get("second", _value)
    assert store.get("first", _value) is first
    store.get("third", _value)
    assert not store.contains("second")
    info = qec.surgery_cache_info()
    assert info["decision_tables"]["evictions"] == 1
    qec.invalidate_surgery_cache(version="other")
    assert store.contains("first")
    cache_state.rotate(tmp_path, info["version"])
    assert not store.contains("first")
    qec.invalidate_surgery_cache(version=info["version"])
    assert store.info()["bytes"] == 0
