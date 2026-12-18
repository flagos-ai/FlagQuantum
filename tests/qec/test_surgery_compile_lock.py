"""Coordinate real independent cold starts without timing assumptions."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")


import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery.cache import cache_state, graph_cache, template_cache
from flagquantum.qec._surgery.decoding import probe

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(os.name != "posix", reason="requires POSIX flock"),
]
pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")
_ENV = "FQ_SURGERY_CACHE_DIR"
_WAIT = "FQ_SURGERY_CACHE_WAIT_SECONDS"
_KEY = ("gate", "h", 3, 0.001)
_OWNER = """
import os,sys
sys.path.insert(0,sys.argv[1])
from flagquantum.qec._surgery.decoding import probe

def pause():
    print("ready",flush=True)
    if input()=="crash":
        os._exit(7)

if sys.argv[2]=="templates":
    def build():
        pause()
        return probe._Program.gate("h",3,0.001)
    p=probe._programs.get(("gate","h",3,0.001),build,backend="pymatching")
else:
    convert=probe.stim_circuit_to_dem_text
    def wrapped(*args,**kwargs):
        pause()
        return convert(*args,**kwargs)
    probe.stim_circuit_to_dem_text=wrapped
    p=probe._Program.gate("h",3,0.001)
print(p.graph_key.hex())
"""


@pytest.mark.parametrize(
    ("layer", "action"),
    [
        ("templates", "finish"),
        ("graphs", "finish"),
        ("templates", "crash"),
        ("templates", "timeout"),
    ],
)
def test_process_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layer: str, action: str
) -> None:
    import select

    monkeypatch.setenv(_ENV, str(tmp_path))
    monkeypatch.setenv(_WAIT, "0" if action == "timeout" else "20")
    cmd = [
        sys.executable,
        "-I",
        "-c",
        _OWNER,
        str(Path(fq.__file__).resolve().parent.parent),
        layer,
    ]
    child = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdin is not None and child.stdout is not None
        assert select.select([child.stdout], [], [], 45)[0]
        assert child.stdout.readline().strip() == "ready"
        before = qec.surgery_cache_info()[layer]
        original = cache_state.record

        def release(name: str, event: str) -> None:
            original(name, event)
            if name == layer and event == "waits" and action != "timeout":
                print(action, file=child.stdin, flush=True)

        monkeypatch.setattr(cache_state, "record", release)

        def build() -> probe._Program:
            if action == "finish":
                pytest.fail("duplicate template compilation")
            return probe._Program.gate("h", 3, 0.001)

        if layer == "graphs":
            monkeypatch.setattr(
                probe,
                "stim_circuit_to_dem_text",
                lambda *a, **kw: pytest.fail("duplicate graph compilation"),
            )
            program = probe._Program.gate("h", 3, 0.001)
        else:
            program = probe._ProgramCache().get(_KEY, build, backend="pymatching")
        after = qec.surgery_cache_info()[layer]
        assert after["waits"] == before["waits"] + 1
        assert after["timeouts"] == before["timeouts"] + int(action == "timeout")
        assert after["coalesced"] == before["coalesced"] + int(action == "finish")
        if action == "timeout":
            assert not list(tmp_path.rglob("*.fqt"))
            print("finish", file=child.stdin, flush=True)
        output, _ = child.communicate(timeout=30)
        assert child.returncode == (7 if action == "crash" else 0)
        if action != "crash":
            assert (
                program.graph_key is not None
                and program.graph_key.hex() == output.strip()
            )
        if layer == "templates":
            item = template_cache._Template.for_job(_KEY, "pymatching")
            assert item and item.read(False)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_lock_failure_is_optional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENV, str(tmp_path))
    (tmp_path / ".surgery-locks").write_text("unavailable")
    before = qec.surgery_cache_info()["graphs"]
    assert probe._Program.gate("h", 3, 0.001).graph.num_edges > 0
    assert (
        qec.surgery_cache_info()["graphs"]["lock_errors"] == before["lock_errors"] + 1
    )
    assert not list(tmp_path.rglob("*.fqg"))


def test_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_ENV, str(tmp_path))
    monkeypatch.setenv(_WAIT, "nan")
    assert qec.surgery_cache_info()["wait_seconds"] == 30
    monkeypatch.setattr(graph_cache, "_SLOTS", 1)
    before = qec.surgery_cache_info()["graphs"]

    def gate(noise: float) -> probe._Program:
        return probe._Program.gate("h", 3, noise)

    gate(0.001)
    path = next(tmp_path.rglob("*.fqg"))
    path.write_bytes(b"truncated")
    gate(0.001)
    gate(0.002)

    def fail(*args: object) -> None:
        raise OSError("read only")

    monkeypatch.setattr(graph_cache, "_publish", fail)
    assert gate(0.003).graph_key is None
    after = qec.surgery_cache_info()["graphs"]
    for key in ("collisions", "invalid_records", "write_errors"):
        assert after[key] > before[key]
    assert after["misses"] == before["misses"] + 4


def test_exception_releases_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENV, str(tmp_path))
    monkeypatch.setenv(_WAIT, "0")
    cache = probe._ProgramCache()

    def fail() -> probe._Program:
        raise OSError("build failed")

    with pytest.raises(OSError, match="build failed"):
        cache.get(_KEY, fail, backend="pymatching")
    cache.get(_KEY, lambda: probe._Program.gate("h", 3, 0.001), backend="pymatching")
    assert len(list(tmp_path.rglob("*.fqt"))) == 1


def test_hits_bypass_locks_and_slots_are_independent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENV, str(tmp_path))
    monkeypatch.setenv(_WAIT, "0")
    gate = probe._Program.gate("h", 3, 0.001)
    path = next(tmp_path.rglob("*.fqg"))
    other = path.with_name("01.fqg" if path.name == "00.fqg" else "00.fqg")
    before = qec.surgery_cache_info()["graphs"]
    with (
        cache_state._claim("graphs", path) as held,
        cache_state._claim("graphs", other) as separate,
    ):
        assert held and separate
        assert probe._Program.gate("h", 3, 0.001).graph == gate.graph
    after = qec.surgery_cache_info()["graphs"]
    assert after["hits"] == before["hits"] + 1
    assert after["waits"] == before["waits"]
