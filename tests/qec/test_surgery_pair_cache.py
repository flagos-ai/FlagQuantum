"""Reuse immutable matching tables without sharing live decoder state."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest

pytest.importorskip("numpy")

import numpy as np
import torch

from flagquantum.experimental import qec
from flagquantum.qec._surgery.accelerators import matching as accelerator
from flagquantum.qec._surgery.cache import cache_state
from flagquantum.qec._surgery.cache import management as cache
from flagquantum.qec._surgery.cache.pair_cache import (
    _DeviceTables,
    _PairCache,
    _TableKey,
)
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
    from flagquantum.qec._surgery.accelerators.metal import _MetalReplay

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
    from flagquantum.qec._surgery.cache.byte_cache import _ByteCache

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


def test_final_only_schedule_reuses_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.qec._surgery.accelerators import scheduling

    class HostReplay(accelerator._TritonReplay):
        def _prepare(self) -> torch.device:
            return torch.device("cpu")

    store = _PairCache()
    monkeypatch.setattr(accelerator, "_pair_tables", store)
    monkeypatch.setattr(scheduling, "_pair_tables", store)
    monkeypatch.setattr(scheduling, "_candidate", lambda: torch.device("cpu"))
    monkeypatch.setattr(accelerator, "_TritonReplay", HostReplay)
    graph = DecodingGraph(
        16, 1, (DecodingGraphEdge((0, 16), 0.1, (0,)), DecodingGraphEdge((8, 16), 0.1))
    )
    first = HostReplay(graph, (8, 8), 3, 1)
    same = HostReplay(graph, (8, 8), 6, 4)
    assert same.pairs is first.pairs and same.plan is first.plan
    assert same.commit == 4 and same.window == 6
    route = scheduling._select(graph, (8, 8), 5, 2, 65536, 2048)
    assert route.reason == "cached_tables" and store.info()["hits"] == 2
    assert HostReplay(graph, (8, 8), 2, 1).pairs is not first.pairs
    with pytest.raises(ValueError, match="invalid window"):
        HostReplay(graph, (8, 8), 3, 3)


def test_native_paths_match_python(monkeypatch: pytest.MonkeyPatch) -> None:
    native = pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    if not hasattr(native, "pair_paths"):
        pytest.skip("rebuild the native extension for pair paths")
    rng = np.random.default_rng(210)
    reference = accelerator._python_paths

    def unexpected(adj: accelerator._Adjacency) -> None:
        pytest.fail("unexpected fallback")

    monkeypatch.setattr(accelerator, "_python_paths", unexpected)
    for size in (1, 7, 16, 70):
        for trial in range(8):
            adj: accelerator._Adjacency = [[] for _ in range(size)]
            for u in range(size):
                for v in range(u):
                    if rng.random() > 0.25:
                        continue
                    weight = (1 << 24) - 1 if trial == 0 else int(rng.integers(1, 5))
                    mask = int(rng.bit_generator.random_raw())
                    adj[u].append((v, weight, mask))
                    adj[v].append((u, weight, mask))
            np.testing.assert_array_equal(accelerator._path_rows(adj), reference(adj))
    # Include disconnected nodes, multiple equal paths, high carry bits and overflow.
    for count in (2, 3, 4):
        adj = [[(1, 1, 1 << bit) for bit in (0, 1, 31, 63)[:count]], [], []]
        np.testing.assert_array_equal(accelerator._path_rows(adj), reference(adj))


def test_native_path_input_validation() -> None:
    native = pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    if not hasattr(native, "pair_paths"):
        pytest.skip("rebuild the native extension for pair paths")
    for size, data in ((0, b""), (2001, b""), (2, b"x")):
        with pytest.raises(ValueError, match="dimensions"):
            native.pair_paths(size, data)
    for edge in [(0, 2, 1, 0), (2, 0, 1, 0), (0, 1, 0, 0), (0, 1, 1 << 24, 0)]:
        with pytest.raises(ValueError, match="edge"):
            native.pair_paths(2, np.asarray(edge, dtype=np.uint64).tobytes())


def test_optional_path_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    adj = [[(1, 2, 1)], [(0, 2, 1)]]
    monkeypatch.setattr(accelerator, "import_module", lambda name: object())
    np.testing.assert_array_equal(
        accelerator._path_rows(adj), accelerator._python_paths(adj)
    )
