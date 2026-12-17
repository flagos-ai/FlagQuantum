"""Round tables must replay exactly without persisting live probe state."""

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from flagquantum.qec._surgery.cache import graph_cache, template_cache
from flagquantum.qec._surgery.decoding import probe

pytestmark = pytest.mark.unit
pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")
_ENV = "FQ_SURGERY_CACHE_DIR"


def forbidden(*args: object, **kwargs: object) -> None:
    pytest.fail("unexpected compilation on a template hit")


@pytest.mark.parametrize("backend", ["pymatching", "native", "fused"])
@pytest.mark.parametrize("noise", [0.0, 0.00123456789])
def test_restore_without_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, noise: float
) -> None:
    if backend != "pymatching":
        pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    if backend == "fused":
        pytest.importorskip("flagquantum.simulation.stabilizer._embedded_stim")
    monkeypatch.setenv(_ENV, str(tmp_path))

    def load() -> probe._Program:
        return probe._ProgramCache().get(
            ("gate", "inject", 3, noise),
            lambda: probe._Program.gate("inject", 3, noise, backend=backend),
            backend=backend,
        )

    writer = load()
    for target, name in [
        (probe, "_channel"),
        (probe, "_ticks"),
        (graph_cache, "_circuit_digest"),
        (probe, "_round_text"),
    ]:
        monkeypatch.setattr(target, name, forbidden)
    reader = load()
    assert reader.rounds == writer.rounds and reader.tail == writer.tail
    assert reader.detector_widths == writer.detector_widths
    assert reader.cache is not writer.cache
    for seed in (17, 41):
        probes = [probe._Probe(p, 19, seed, 5, 1, Counter()) for p in (writer, reader)]
        for s in probes:
            s.advance(1, {0: [("X", 0)]})
            s.advance(len(writer.rounds) - 1, {})
        np.testing.assert_array_equal(probes[0].finish(), probes[1].finish())
        assert probes[0].counts == probes[1].counts


def test_invalid_or_missing_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENV, str(tmp_path))
    key = ("gate", "storage", 3, 0.001)

    def load() -> probe._Program:
        return probe._ProgramCache().get(
            key, lambda: probe._Program.gate("storage", 3, 0.001), backend="pymatching"
        )

    expected = load()
    item = template_cache._Template.for_job(key, "pymatching")
    assert item is not None and expected.graph_key is not None
    original = item.path.read_bytes()
    for payload in (
        b"bad",
        b'[["TICK",""],[8,1]]',
        b'[["TICK",""],[0,0]]',
        b'[["INVALID",""],[0,1]]',
        b'[[""],[true]]',
    ):
        graph_cache._publish(item.path, item.key, expected.graph_key + payload)
        assert load().graph == expected.graph
        assert item.path.read_bytes() == original
    item.path.write_bytes(original[:-1])
    assert load().rounds == expected.rounds
    assert item.path.read_bytes() == original
    next(tmp_path.rglob("*.fqg")).write_bytes(b"incomplete")
    assert load().graph == expected.graph
    assert item.read(False) is not None
    monkeypatch.setattr(template_cache, "_REVISION", 99)
    assert template_cache._Template.for_job(key, "pymatching") != item


def test_optional_and_unwritable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(_ENV, raising=False)
    assert template_cache._Template.for_job(("gate",), "native") is None
    monkeypatch.setenv(_ENV, str(tmp_path))
    (tmp_path / "surgery-templates").write_bytes(b"busy")
    program = probe._ProgramCache().get(
        ("gate", "h", 3, 0.001),
        lambda: probe._Program.gate("h", 3, 0.001),
        backend="pymatching",
    )
    assert program.rounds


def test_independent_gate_processes(tmp_path: Path) -> None:
    code = """
import sys
sys.path.insert(0,sys.argv[1])
from flagquantum.qec._surgery.decoding import probe
def build():
    if sys.argv[2] == "read":
        raise AssertionError("recompiled")
    return probe._Program.gate("inject",3,.001)
p=probe._programs.get(("gate","inject",3,.001),build,backend="pymatching")
print(p.detector_widths,p.graph.num_edges)
"""
    cmd = [
        sys.executable,
        "-I",
        "-c",
        code,
        str(Path(fq.__file__).resolve().parent.parent),
    ]
    env = dict(os.environ, FQ_SURGERY_CACHE_DIR=str(tmp_path))
    results = [
        subprocess.check_output([*cmd, mode], env=env, timeout=60)
        for mode in ("write", "read")
    ]
    assert results[0] == results[1]
