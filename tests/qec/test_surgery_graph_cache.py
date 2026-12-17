"""Persistent decoding graphs are optional and validated before reuse."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")


import flagquantum as fq
from flagquantum.qec._surgery.cache import graph_cache
from flagquantum.qec._surgery.decoding import probe

pytestmark = pytest.mark.unit
stim = pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")
_ENV = "FQ_SURGERY_CACHE_DIR"


@pytest.mark.parametrize("native", [False, True])
def test_exact_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    monkeypatch.setenv(_ENV, str(tmp_path))
    c = probe._channel("inject", 3, 0.003)
    initial = probe._Program(c, 0.003, native=native)

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("recompiled an identical graph")

    monkeypatch.setattr(probe, "_native_graph", unexpected)
    monkeypatch.setattr(probe, "stim_circuit_to_dem_text", unexpected)
    loaded = probe._Program(c, 0.003, native=native)
    assert loaded.graph == initial.graph
    assert loaded.graph is not initial.graph
    assert loaded.cache is not initial.cache
    assert loaded.cache.local.native is None
    assert loaded.detector_widths == initial.detector_widths


def test_key_tracks_exact_inputs_and_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    import pymatching

    a = stim.Circuit("REPEAT 2 {\n X_ERROR(0.123456781) 0\n}")
    b = stim.Circuit("REPEAT 2 {\n X_ERROR(0.123456782) 0\n}")
    assert str(a) == str(b)
    key = graph_cache._key(a, True, 0.001)
    assert graph_cache._key(b, True, 0.001) != key
    assert graph_cache._key(a, False, 0.001) != key
    assert graph_cache._key(a, True, 0.0) != key
    for module, field in (
        (graph_cache, "_SCHEMA"),
        (graph_cache, "__version__"),
        (stim, "__version__"),
        (pymatching, "__version__"),
    ):
        with monkeypatch.context() as change:
            change.setattr(module, field, "other")
            assert graph_cache._key(a, True, 0.001) != key


def test_repair_and_collision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_ENV, str(tmp_path))
    monkeypatch.setattr(graph_cache, "_SLOTS", 1)
    expected = probe._Program.gate("storage", 3, 0.001).graph
    path = next(tmp_path.rglob("*.fqg"))
    good = path.read_bytes()
    key = good[:32]
    invalid = b"[[0,999999,0.1,[]]]"
    for bad in (
        good[:40],
        good[:-1] + b"!",
        key + hashlib.sha256(key + invalid).digest() + invalid,
    ):
        path.write_bytes(bad)
        assert probe._Program.gate("storage", 3, 0.001).graph == expected
        assert path.read_bytes() == good
    assert probe._Program.gate("h", 3, 0.002).graph != expected
    assert path.read_bytes() != good
    assert probe._Program.gate("storage", 3, 0.001).graph == expected
    assert path.read_bytes() == good


def test_optional_and_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_ENV, raising=False)
    expected = probe._Program.gate("storage", 3, 0.001).graph
    monkeypatch.setenv(_ENV, str(tmp_path))
    with monkeypatch.context() as change:
        change.setattr(graph_cache, "_MAX_BYTES", 65)
        assert probe._Program.gate("storage", 3, 0.001).graph == expected
    assert not list(tmp_path.iterdir())
    (tmp_path / "surgery-graphs").write_text("unavailable")
    assert probe._Program.gate("storage", 3, 0.001).graph == expected


def test_restart_and_concurrent_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENV, str(tmp_path))
    code = """
import sys
sys.path.insert(0,sys.argv[1])
from flagquantum.qec._surgery.decoding import probe
def fail(*args, **kwargs):
    raise AssertionError("unexpected recompile")
if sys.argv[2] == "read":
    probe.stim_circuit_to_dem_text = fail
print(probe._Program.gate("inject", 3, 0.001).graph.num_edges)
"""
    cmd = [
        sys.executable,
        "-I",
        "-c",
        code,
        str(Path(fq.__file__).resolve().parent.parent),
    ]
    writers = [
        subprocess.Popen([*cmd, "write"], stdout=subprocess.PIPE) for _ in range(2)
    ]
    try:
        outputs = [p.communicate(timeout=60)[0] for p in writers]
        assert all(p.returncode == 0 for p in writers)
    finally:
        for p in writers:
            if p.poll() is None:
                p.kill()
                p.wait()
    assert (
        outputs[0] == outputs[1] == subprocess.check_output([*cmd, "read"], timeout=60)
    )
    assert len(list((tmp_path / "surgery-graphs").iterdir())) == 1
