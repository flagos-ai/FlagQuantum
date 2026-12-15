"""Opt-in, bounded disk cache of generated surgery decoding graphs."""

from __future__ import annotations

import hashlib
import os
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge
from flagquantum.version import __version__

if TYPE_CHECKING:
    import stim

# Bump when changing the graph compiler semantics or record layout.
_SCHEMA = 2
_SLOTS = 128
_MAX_BYTES = 4 * 1024 * 1024
_MAX_EDGES = 131072


def _circuit_digest(circuit: stim.Circuit) -> bytes:
    """Include exact parameters even for nested, rounded Stim instructions."""
    import stim

    digest = hashlib.sha256()
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            record = (
                "repeat",
                op.tag,
                op.repeat_count,
                _circuit_digest(op.body_copy()),
            )
        else:
            record = (op.name, op.tag, op.gate_args_copy(), op.targets_copy())
        digest.update(repr(record).encode("utf-8"))
        digest.update(b"\n")
    return digest.digest()


def _key(circuit: stim.Circuit, native: bool, noise: float) -> bytes:
    import stim

    matching_version = None
    if native:
        import pymatching

        matching_version = pymatching.__version__
    identity = (
        _SCHEMA,
        __version__,
        stim.__version__,
        matching_version,
        native,
        float(noise).hex(),
        circuit.num_detectors,
        circuit.num_observables,
    )
    return hashlib.sha256(repr(identity).encode() + _circuit_digest(circuit)).digest()


_HEADER = struct.Struct("<4sI")
_EDGE = struct.Struct("<IIdI")
_LABEL = struct.Struct("<I")


@dataclass(frozen=True)
class _NativeGraph:
    """Immutable C++ edges. Each active matcher still owns its workspace."""

    num_detectors: int
    num_observables: int
    num_edges: int
    topology: Any


def _decode(
    payload: bytes, circuit: stim.Circuit, direct: bool
) -> DecodingGraph | _NativeGraph:
    magic, count = _HEADER.unpack_from(payload)
    if magic != b"FQG2" or count > _MAX_EDGES:
        raise ValueError("invalid binary graph header")
    n, m = circuit.num_detectors, circuit.num_observables
    if direct:
        try:
            from flagquantum.qec.decoders import _sparse_blossom

            load = _sparse_blossom.load_topology
        except (ImportError, AttributeError):
            pass
        else:
            return _NativeGraph(n, m, count, load(n, m, payload))

    edges = []
    offset = _HEADER.size
    for _ in range(count):
        i, j, probability, size = _EDGE.unpack_from(payload, offset)
        offset += _EDGE.size
        end = offset + _LABEL.size * size
        if size > m or end > len(payload):
            raise ValueError("invalid binary label count")
        labels = tuple(x for (x,) in _LABEL.iter_unpack(payload[offset:end]))
        edge = DecodingGraphEdge((i, j), probability, labels)
        if edge.observables != labels:
            raise ValueError("invalid binary labels")
        edges.append(edge)
        offset = end
    if offset != len(payload):
        raise ValueError("trailing graph bytes")
    graph = DecodingGraph(n, m, tuple(edges))
    if graph.edges != tuple(edges):
        raise ValueError("unsorted graph edges")
    return graph


def _read(
    path: Path, key: bytes, circuit: stim.Circuit, direct: bool = False
) -> DecodingGraph | _NativeGraph | None:
    try:
        if not path.is_file():
            return None
        with path.open("rb") as stream:
            data = stream.read(_MAX_BYTES + 1)
        if len(data) > _MAX_BYTES or data[:32] != key:
            return None
        payload = data[64:]
        if hashlib.sha256(key + payload).digest() != data[32:64]:
            return None
        return _decode(payload, circuit, direct)
    except (OSError, ValueError, struct.error):
        return None


def _write(path: Path, key: bytes, graph: DecodingGraph) -> None:
    if (
        graph.num_edges > _MAX_EDGES
        or max(graph.num_detectors, graph.num_observables) > 0xFFFFFFFF
    ):
        return
    payload = bytearray(_HEADER.pack(b"FQG2", graph.num_edges))
    for edge in graph.edges:
        size = len(edge.observables)
        if len(payload) + _EDGE.size + size * _LABEL.size + 64 > _MAX_BYTES:
            return
        payload.extend(_EDGE.pack(*edge.detectors, edge.probability, size))
        for label in edge.observables:
            payload.extend(_LABEL.pack(label))
    if len(payload) + 64 > _MAX_BYTES:
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(key + hashlib.sha256(key + payload).digest() + payload)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _cached_graph(
    circuit: stim.Circuit,
    native: bool,
    noise: float,
    build: Callable[[], DecodingGraph],
    *,
    direct: bool = False,
) -> DecodingGraph | _NativeGraph:
    """Use a direct-mapped slot. Collisions and concurrent replacement are misses."""
    root = os.environ.get("FQ_SURGERY_CACHE_DIR")
    if not root:
        return build()
    key = _key(circuit, native, noise)
    path = Path(root) / "surgery-graphs" / f"{key[0] % _SLOTS:02x}.fqg"
    graph = _read(path, key, circuit, direct)
    if graph is not None:
        return graph
    graph = build()
    if (graph.num_detectors, graph.num_observables) == (
        circuit.num_detectors,
        circuit.num_observables,
    ):
        try:
            _write(path, key, graph)
        except OSError:
            # A read-only or full cache should not prevent execution.
            pass
    return graph
