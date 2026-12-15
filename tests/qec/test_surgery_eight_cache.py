"""Process-local sharing and invalidation of certified eight-edge draws."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep

import numpy as np
import pytest

from flagquantum.experimental import qec
from flagquantum.qec._surgery import cache_state, eight_cache
from flagquantum.qec._surgery.eight import _Eight, _transitions
from flagquantum.qec._surgery.eight_cache import _ProofCache
from flagquantum.qec._surgery.paths import _END, _START
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

pytestmark = pytest.mark.unit
pytest.importorskip("pymatching")
pytest.importorskip("scipy")

_EDGES = [
    (0, _START),
    (0, 1),
    (0, 2),
    (1, 2),
    (1, 3),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, _END),
]
_WINDOWS = [dict(left=0, stop=7, right=7, gap=None)]


def _graph(p: float = 0.01) -> DecodingGraph:
    return DecodingGraph(
        7, 1, tuple(DecodingGraphEdge((a, 7 if b < 0 else b), p) for a, b in _EDGES)
    )


def _law(odds: float = 1.0, *, reverse: bool = False) -> _Eight:
    ids = np.arange(len(_EDGES))
    if reverse:
        ids = ids[::-1]
    weights = np.ones(len(ids))
    weights[ids == 0] = odds
    transitions = _transitions(_EDGES)
    assert transitions is not None
    return _Eight(transitions, ids, weights)


def test_proof_reuse_preserves_caller_mechanisms_and_read_only_tables() -> None:
    cache = _ProofCache()
    first, second = _law(), _law(reverse=True)
    fraction = cache.apply(_graph(), _EDGES, _WINDOWS, first)
    assert 0 < fraction < 1
    assert cache.apply(_graph(), list(_EDGES), _WINDOWS, second) == fraction
    assert first.cdf is second.cdf and first.residual is second.residual
    assert first.cdf is not None and not first.cdf.flags.writeable
    assert first.residual is not None and not first.residual.flags.writeable
    a = first.draw(100, np.random.default_rng(74))
    b = second.draw(100, np.random.default_rng(74))
    np.testing.assert_array_equal(a, len(_EDGES) - 1 - b)
    assert cache.info()["hits"] == 1 and cache.info()["misses"] == 1
    assert cache.info()["bytes"] == first.cdf.nbytes + first.residual.nbytes


def test_proof_identity_and_generation(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FQ_SURGERY_CACHE_DIR", str(tmp_path))
    cache = _ProofCache(limit=8)
    cache.apply(_graph(), _EDGES, _WINDOWS, _law())
    cache.apply(_graph(np.nextafter(0.01, 1.0)), _EDGES, _WINDOWS, _law())
    cache.apply(_graph(), _EDGES, _WINDOWS, _law(np.nextafter(1.0, 2.0)))
    cache.apply(_graph(), _EDGES, [dict(_WINDOWS[0], stop=6)], _law())
    cache.apply(_graph(), _EDGES, [dict(_WINDOWS[0], gap=8)], _law())
    edges = _EDGES[::-1]
    transitions = _transitions(edges)
    assert transitions is not None
    cache.apply(
        _graph(), edges, _WINDOWS, _Eight(transitions, np.arange(10), np.ones(10))
    )
    cache_state.rotate(tmp_path, qec.surgery_cache_info()["version"])
    cache.apply(_graph(), _EDGES, _WINDOWS, _law())
    assert cache.info()["misses"] == 7 and cache.info()["hits"] == 0


def test_proof_cache_lru_and_byte_limits() -> None:
    cache = _ProofCache()
    for weight in (1, 2, 1, 3, 1, 2):
        cache.apply(_graph(), _EDGES, _WINDOWS, _law(weight))
    stats = cache.info()
    assert stats["hits"] == 2 and stats["evictions"] == 2 and stats["entries"] == 2
    size = stats["bytes"] // 2
    bounded = _ProofCache(budget=size)
    for weight in (1, 2):
        bounded.apply(_graph(), _EDGES, _WINDOWS, _law(weight))
    assert bounded.info()["bytes"] == size and bounded.info()["evictions"] == 1
    tiny = _ProofCache(budget=size - 1)
    assert tiny.apply(_graph(), _EDGES, _WINDOWS, _law()) < 1
    assert tiny.info()["bytes"] == tiny.info()["entries"] == 0


def test_proof_cache_does_not_retain_fallback_or_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = _ProofCache()

    def fail(*args):
        raise RuntimeError("proof failed")

    with monkeypatch.context() as patch:
        patch.setattr(eight_cache, "_certify_eight", fail)
        with pytest.raises(RuntimeError, match="proof failed"):
            cache.apply(_graph(), _EDGES, _WINDOWS, _law())
        patch.setattr(eight_cache, "_certify_eight", lambda *_: 1.0)
        assert cache.apply(_graph(), _EDGES, _WINDOWS, _law()) == 1
    assert cache.info()["pending"] == cache.info()["entries"] == 0
    assert cache.apply(_graph(), _EDGES, _WINDOWS, _law()) < 1
    assert cache.info()["misses"] == 3


def test_proof_cache_coalesces_and_retires_inflight_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = _ProofCache()
    started, release = Event(), Event()
    original = eight_cache._certify_eight

    def blocked(*args):
        started.set()
        assert release.wait(10)
        return original(*args)

    monkeypatch.setattr(eight_cache, "_certify_eight", blocked)
    a, b = _law(), _law()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(cache.apply, _graph(), _EDGES, _WINDOWS, a)
        try:
            assert started.wait(5)
            second = pool.submit(cache.apply, _graph(), _EDGES, _WINDOWS, b)
            deadline = monotonic() + 5
            while not cache.info()["waits"] and monotonic() < deadline:
                sleep(0.005)
            assert cache.info()["waits"] == cache.info()["pending"] == 1
            cache.clear()
        finally:
            release.set()
        assert first.result() == second.result() < 1
    assert a.residual is b.residual
    assert cache.info()["entries"] == cache.info()["pending"] == 0
    assert cache.apply(_graph(), _EDGES, _WINDOWS, _law()) < 1
    assert cache.info()["misses"] == 2


def test_public_invalidation_releases_only_current_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FQ_SURGERY_CACHE_DIR", raising=False)
    version = qec.surgery_cache_info()["version"]
    qec.invalidate_surgery_cache(version=version)
    eight_cache._proofs.apply(_graph(), _EDGES, _WINDOWS, _law())
    assert qec.invalidate_surgery_cache(version="other")["released"] == 0
    assert qec.surgery_cache_info()["eight_proofs"]["entries"] == 1
    assert qec.invalidate_surgery_cache(version=version)["released"] == 1
    assert qec.surgery_cache_info()["eight_proofs"]["bytes"] == 0
