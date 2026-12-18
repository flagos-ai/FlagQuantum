"""Binary cache parity, malformed records and independent native workspaces."""

import hashlib
import struct
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("numpy")

import numpy as np

from flagquantum.qec._surgery.cache import graph_cache as disk
from flagquantum.qec._surgery.decoding.probe import _Probe, _Program

pytestmark = pytest.mark.unit
stim = pytest.importorskip("stim", minversion="1.16")
ext = pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")


def edge(
    a: int = 0, b: int = 2, p: float = 0.1, labels: tuple[int, ...] = (0,)
) -> bytes:
    return struct.pack("<IIdI" + "I" * len(labels), a, b, p, len(labels), *labels)


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"FQG1" + bytes(4),
        b"FQG2" + b"\xff" * 4,
        b"FQG2" + struct.pack("<I", 2) + edge(p=0.2) + edge(p=0.1),
        *[
            b"FQG2" + struct.pack("<I", 1) + e
            for e in (
                edge()[:-1],
                edge() + b"!",
                edge(1, 1),
                edge(0, 3),
                edge(p=0),
                edge(p=0.51),
                edge(p=float("nan")),
                edge(p=float("inf")),
                edge(labels=(2,)),
                edge(labels=(0, 0)),
                edge(labels=(1, 0)),
                struct.pack("<IIdI", 0, 2, 0.1, 2**32 - 1),
            )
        ],
    ],
)
def test_bad_record(payload: bytes) -> None:
    with pytest.raises(ValueError):
        ext.load_topology(2, 2, payload)


def test_binary_boundary_and_wide_labels() -> None:
    payload = b"FQG2" + struct.pack("<I", 1) + edge(labels=(0, 65))
    topology = ext.load_topology(2, 66, payload)
    with pytest.raises(ValueError, match="dimensions"):
        ext.create_graph(2, 1, topology, 128)
    for bit in (1, 0, 1):
        graph = ext.create_graph(2, 66, topology, 128)
        stream = ext.create_stream(graph, 1, 2, 1, -1)
        ext.push_packet(stream, bytes([bit]), (2,), False)
        result = ext.advance_stream(stream)[-1]
        assert result == bytes([bit]) + bytes(64) + bytes([bit])


@pytest.mark.parametrize("backend", ["native", "fused"])
def test_no_python_edges_on_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    if backend == "fused":
        pytest.importorskip("flagquantum.simulation.stabilizer._embedded_stim")
    monkeypatch.setenv("FQ_SURGERY_CACHE_DIR", str(tmp_path))
    source = _Program.gate("inject", 3, 0.003, backend=backend)
    path = next(tmp_path.rglob("*.fqg"))
    assert path.read_bytes()[64:68] == b"FQG2"

    def fail(*args: object) -> None:
        pytest.fail("constructed Python edges during native reload")

    monkeypatch.setattr(disk, "DecodingGraphEdge", fail)
    loaded = _Program.gate("inject", 3, 0.003, backend=backend)
    assert isinstance(loaded.graph, disk._NativeGraph)
    assert loaded.graph.num_edges == source.graph.num_edges
    probes = [_Probe(p, 64, 42, 5, 1, Counter()) for p in (source, loaded)]
    for s in probes:
        s.advance(len(source.rounds), {0: [("X", 0)]})
    np.testing.assert_array_equal(probes[0].finish(), probes[1].finish())
    assert probes[0].counts == probes[1].counts
    monkeypatch.undo()
    assert loaded.graph.materialize() == source.graph


def test_invalid_binary_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FQ_SURGERY_CACHE_DIR", str(tmp_path))
    _Program.gate("storage", 3, 0.001)
    path = next(tmp_path.rglob("*.fqg"))
    original = path.read_bytes()
    key = original[:32]
    for payload in (b"[]", original[64:-1], original[64:] + b"!"):
        path.write_bytes(key + hashlib.sha256(key + payload).digest() + payload)
        _Program.gate("storage", 3, 0.001, backend="native")
        assert path.read_bytes() == original
