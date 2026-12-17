"""Process-local sharing and invalidation of certified eight-edge draws."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery.cache import cache_state, eight_cache, eight_disk
from flagquantum.qec._surgery.cache.eight_cache import _ProofCache
from flagquantum.qec._surgery.certification.eight_edge import _Eight, _transitions
from flagquantum.qec._surgery.sampling.paths import _END, _START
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
    assert first.proof_token is not None and first.proof_token is second.proof_token
    assert first.cdf is second.cdf and first.residual is second.residual
    assert first.cdf is not None and not first.cdf.flags.writeable
    assert first.residual is not None and not first.residual.flags.writeable
    a = first.draw(100, np.random.default_rng(74))
    b = second.draw(100, np.random.default_rng(74))
    np.testing.assert_array_equal(a, len(_EDGES) - 1 - b)
    assert cache.info()["hits"] == 1 and cache.info()["misses"] == 1
    assert cache.info()["bytes"] == first.cdf.nbytes + first.residual.nbytes
    cache.clear()
    fresh = _law()
    assert cache.apply(_graph(), _EDGES, _WINDOWS, fresh) == fraction
    assert fresh.proof_token is not first.proof_token


@pytest.fixture(autouse=True)
def _disable_external_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FQ_SURGERY_CACHE_DIR", raising=False)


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


def test_proof_disk_restart_and_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FQ_SURGERY_CACHE_DIR", str(tmp_path))
    cache = _ProofCache()
    first = _law()
    cache.apply(_graph(), _EDGES, _WINDOWS, first)
    draws = first.draw(100, np.random.default_rng(55))
    child = """
import runpy,sys
sys.path.insert(0,sys.argv[1])
m=runpy.run_path(sys.argv[2])
qec=m["qec"]
law=m["_law"]()
m["_ProofCache"]().apply(m["_graph"](),m["_EDGES"],m["_WINDOWS"],law)
info=qec.surgery_cache_info()
assert info["eight_proofs_disk"]["hits"]==1, info
print(law.draw(100,m["np"].random.default_rng(55)).tobytes().hex())
qec.invalidate_surgery_cache(version=info["version"])
"""
    output = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-c",
            child,
            str(Path(fq.__file__).resolve().parent.parent),
            str(Path(__file__).resolve()),
        ],
        text=True,
    )
    assert output.strip() == draws.tobytes().hex()
    cache.apply(_graph(), _EDGES, _WINDOWS, _law())
    assert cache.info()["misses"] == 2


@pytest.mark.parametrize(
    "damage", ["truncated", "checksum", "index", "fraction", "oversize"]
)
def test_proof_disk_rebuilds_invalid_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    monkeypatch.setenv("FQ_SURGERY_CACHE_DIR", str(tmp_path))
    first = _law()
    rate = _ProofCache().apply(_graph(), _EDGES, _WINDOWS, first)
    (path,) = tmp_path.glob("surgery-eight_proofs_disk/*.fqe")
    original = path.read_bytes()
    if damage == "truncated":
        path.write_bytes(original[:-1])
    elif damage == "checksum":
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    elif damage == "oversize":
        path.write_bytes(
            original[:64]
            + eight_disk._HEADER.pack(b"FQE1", eight_disk._LIMIT + 1, rate)
        )
    else:
        assert first.residual is not None
        words = first.residual.copy()
        if damage == "index":
            words[0, 0] = len(_EDGES)
        eight_disk._write(
            path,
            original[:32],
            original[-64:],
            rate if damage == "index" else rate / 2,
            words,
        )
    before = qec.surgery_cache_info()["eight_proofs_disk"]
    new = _law()
    assert _ProofCache().apply(_graph(), _EDGES, _WINDOWS, new) == rate
    after = qec.surgery_cache_info()["eight_proofs_disk"]
    assert after["invalid_records"] > before["invalid_records"]
    assert after["misses"] == before["misses"] + 1
    assert path.read_bytes() == original
    np.testing.assert_array_equal(first.cdf, new.cdf)


@pytest.mark.skipif(os.name != "posix", reason="directory locks require POSIX")
def test_proof_disk_prunes_only_verified_retired_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FQ_SURGERY_CACHE_DIR", str(tmp_path))
    _ProofCache().apply(_graph(), _EDGES, _WINDOWS, _law())
    info = qec.surgery_cache_info()
    disk = info["eight_proofs_disk"]
    assert disk["files"] == 1 and 0 < disk["bytes"] <= disk["max_file_bytes"]
    assert not qec.prune_surgery_cache()["removed"]
    qec.invalidate_surgery_cache(version=info["version"])
    (path,) = tmp_path.glob("surgery-eight_proofs_disk/*.fqe")
    original = path.read_bytes()
    path.write_bytes(original[:-1])
    assert not qec.prune_surgery_cache()["removed"]
    path.write_bytes(original)
    preview = qec.prune_surgery_cache(dry_run=True)
    assert preview["eight_proofs_disk"] == dict(files=1, bytes=len(original))
    assert not preview["removed"] and path.exists()
    result = qec.prune_surgery_cache()
    assert result["removed"] == 1 and result["reclaimed_bytes"] == len(original)
    assert not path.exists()


def test_proof_disk_failure_is_optional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FQ_SURGERY_CACHE_DIR", str(tmp_path))
    (tmp_path / "surgery-eight_proofs_disk").write_text("not a directory")
    before = qec.surgery_cache_info()["eight_proofs_disk"]
    assert _ProofCache().apply(_graph(), _EDGES, _WINDOWS, _law()) < 1
    after = qec.surgery_cache_info()["eight_proofs_disk"]
    assert after["write_errors"] == before["write_errors"] + 1
    assert after["files"] == 0


def test_proof_disk_avoids_stale_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FQ_SURGERY_CACHE_DIR", str(tmp_path))
    original = eight_cache._certify_eight

    def rotate(*args):
        cache_state.rotate(tmp_path, qec.surgery_cache_info()["version"])
        return original(*args)

    monkeypatch.setattr(eight_cache, "_certify_eight", rotate)
    assert _ProofCache().apply(_graph(), _EDGES, _WINDOWS, _law()) < 1
    assert qec.surgery_cache_info()["eight_proofs_disk"]["files"] == 0


def test_native_certificate_has_separate_memory_and_disk_keys() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    cache = _ProofCache()
    first, second = _law(), _law()
    baseline = cache.apply(_graph(), _EDGES, _WINDOWS, first)
    native = [dict(_WINDOWS[0], backend="native")]
    assert cache.apply(_graph(), _EDGES, native, second) == baseline
    assert first.cdf is not second.cdf
    for tag in (b"test", b"rotated", b"another release"):
        slots = {
            key.native: eight_disk._identity(key, tag)[0] % eight_disk._SLOTS
            for key in cache.entries
        }
        assert slots[True] == (slots[False] + 1) % eight_disk._SLOTS


def test_alternating_backends_reuse_disk_proofs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    monkeypatch.setenv("FQ_SURGERY_CACHE_DIR", str(tmp_path))
    native = [dict(_WINDOWS[0], backend="native")]
    for windows in (_WINDOWS, native):
        _ProofCache().apply(_graph(), _EDGES, windows, _law())

    def fail(*args: object) -> None:
        pytest.fail("rebuilt a proof after changing matching backends")

    monkeypatch.setattr(eight_cache, "_certify_eight", fail)
    for windows in (_WINDOWS, native):
        assert 0 < _ProofCache().apply(_graph(), _EDGES, windows, _law()) < 1
    assert len(list(tmp_path.glob("surgery-eight_proofs_disk/*.fqe"))) == 2
    qec.invalidate_surgery_cache(version=qec.surgery_cache_info()["version"])
    assert qec.prune_surgery_cache()["removed"] == 2
