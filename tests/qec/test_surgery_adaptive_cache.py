"""Priority aging, bounded retention and safe physical reclamation."""

import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Event

import pytest

pytest.importorskip("numpy")


from flagquantum.experimental import qec
from flagquantum.qec._surgery.cache import cache_state, graph_cache
from flagquantum.qec._surgery.decoding import probe

pytestmark = pytest.mark.unit
pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")
_ENV = "FQ_SURGERY_CACHE_DIR"
_posix = pytest.mark.skipif(os.name != "posix", reason="directory locks require POSIX")


@pytest.mark.parametrize(
    ("sequence", "times", "victim"),
    [
        ("abac", (1, 1, 1), "b"),  # tie broken by reuse
        ("aabc", (1, 1, 1), "b"),  # older but reused
        ("abc", (9, 1, 1), "b"),  # older but expensive
        ("abc", (1, 1, 1), "a"),  # exact tie
    ],
)
def test_priority(
    sequence: str, times: tuple[int, ...], victim: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(_ENV, raising=False)
    program = probe._Program.gate("h", 3, 0.001)
    cache = probe._ProgramCache(limit=2)
    ticks = iter(
        t for elapsed in (*times, *([1] * 20)) for t in (0, elapsed * 1_000_000)
    )
    monkeypatch.setattr(probe, "perf_counter_ns", lambda: next(ticks))
    for name in sequence:
        cache.get((name,), lambda: program)
    assert (victim,) not in cache.entries
    assert cache.evictions == 1
    for i in range(20):
        cache.get((i,), lambda: program)
    assert list(cache.entries) == [(18,), (19,)]
    assert cache.weights.keys() == cache.entries.keys()
    assert cache.clear() == 2 and not cache.weights and cache.floor == 0


def test_budget_and_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_ENV, raising=False)
    small = probe._Program.gate("h", 3, 0.001)
    large = probe._Program.gate("h", 5, 0.001)

    def units(p: probe._Program) -> int:
        return p.graph.num_edges + p.graph.num_detectors + len(p.rounds)

    cache = probe._ProgramCache(limit=10, budget=units(small) + units(large))
    monkeypatch.setattr(probe, "perf_counter_ns", lambda: 0)
    for i, p in enumerate((small, large, small)):
        cache.get((i,), lambda p=p: p)
    assert list(cache.entries) == [(0,), (2,)]
    assert cache.retained == 2 * units(small) <= cache.budget


def test_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_ENV, raising=False)
    assert qec.prune_surgery_cache()["removed"] == 0
    with pytest.raises(ValueError):
        qec.prune_surgery_cache(version=" ")
    assert qec.surgery_cache_info()["memory"]["policy"] == "greedy_dual_size_frequency"


@_posix
def test_prune_vm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_ENV, str(tmp_path))
    cache = probe._ProgramCache()
    cache.get(
        ("gate", "h", 3, 0.001),
        lambda: probe._Program.gate("h", 3, 0.001),
        backend="pymatching",
    )
    info = qec.surgery_cache_info()
    assert not qec.prune_surgery_cache()["removed"]
    qec.invalidate_surgery_cache(version=info["version"])
    qec.invalidate_surgery_cache(version="other")
    assert not qec.prune_surgery_cache(version="other")["removed"]
    preview = qec.prune_surgery_cache(dry_run=True)
    assert preview["removed"] == preview["reclaimed_bytes"] == 0
    for layer in ("templates", "graphs"):
        assert preview[layer]["files"] == 1
        assert preview[layer]["bytes"] == info[layer]["bytes"]
    result = qec.prune_surgery_cache()
    assert result["removed"] == 2
    assert (
        result["reclaimed_bytes"]
        == info["templates"]["bytes"] + info["graphs"]["bytes"]
    )
    assert not qec.prune_surgery_cache()["removed"]


@_posix
def test_preserve_unverified_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENV, str(tmp_path))
    version = qec.surgery_cache_info()["version"]
    old = cache_state.tag(version, b"")
    qec.invalidate_surgery_cache(version=version)
    now = cache_state.tag(version, cache_state.generation(tmp_path, version))
    folder = tmp_path / "surgery-graphs"
    for i, tag in enumerate((old, now, cache_state.tag("other", b""), b"", old)):
        key = bytes([i]) * 32
        graph_cache._publish(
            graph_cache._graph_path(tmp_path, key), key, b"payload", tag
        )
    (folder / "04.fqg").write_bytes(b"broken")
    (folder / "05.fqg").symlink_to(folder / "01.fqg")
    (folder / "unrelated").write_text("keep")
    assert graph_cache._read_record(folder / "03.fqg", bytes([3]) * 32) == b"payload"
    assert qec.prune_surgery_cache()["removed"] == 1
    assert not (folder / "00.fqg").exists()
    assert len(list(folder.iterdir())) == 6
    cache_state._marker(tmp_path, version).write_bytes(b"bad")
    with pytest.raises(OSError):
        qec.prune_surgery_cache()
    assert (folder / "01.fqg").is_file()


@_posix
def test_replacement_during_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENV, str(tmp_path))
    version = qec.surgery_cache_info()["version"]
    key = bytes(32)
    path = graph_cache._graph_path(tmp_path, key)
    graph_cache._publish(path, key, b"old", cache_state.tag(version, b""))
    qec.invalidate_surgery_cache(version=version)
    current = cache_state.tag(version, cache_state.generation(tmp_path, version))
    inspected, resume = Event(), Event()
    read = graph_cache._record

    def pause(slot: Path) -> tuple[bytes, bytes, bytes] | None:
        data = read(slot)
        if slot == path:
            inspected.set()
            assert resume.wait(10)
        return data

    with monkeypatch.context() as patch, ThreadPoolExecutor(2) as pool:
        patch.setattr(graph_cache, "_record", pause)
        scan = pool.submit(qec.prune_surgery_cache)
        try:
            assert inspected.wait(10)
            writer = pool.submit(graph_cache._publish, path, key, b"live", current)
            with pytest.raises(TimeoutError):
                writer.result(timeout=0.1)
        finally:
            resume.set()
        assert scan.result()["removed"] == 1
        writer.result()
    assert graph_cache._read_record(path, key) == b"live"
