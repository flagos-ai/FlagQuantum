"""Opt-in, bounded disk cache of generated surgery decoding graphs."""

from __future__ import annotations

import hashlib
import os
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, Protocol

from flagquantum.qec._surgery import cache_state as metrics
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
    return hashlib.sha256(
        repr(identity).encode()
        + _circuit_digest(circuit)
        + metrics.generation(metrics.directory(), __version__)
    ).digest()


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


class _Shape(Protocol):
    @property
    def num_detectors(self) -> int: ...

    @property
    def num_observables(self) -> int: ...


def _decode(
    payload: bytes, circuit: _Shape, direct: bool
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


def _read_record(path: Path, key: bytes) -> bytes | None:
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
        return payload
    except OSError:
        return None


def _read(
    path: Path, key: bytes, circuit: _Shape, direct: bool = False
) -> DecodingGraph | _NativeGraph | None:
    graph = None
    payload = _read_record(path, key)
    if payload is not None:
        try:
            graph = _decode(payload, circuit, direct)
        except (ValueError, struct.error):
            pass
    metrics.record("graphs", "hits" if graph is not None else "misses")
    return graph


def _write(path: Path, key: bytes, graph: DecodingGraph) -> bool:
    if (
        graph.num_edges > _MAX_EDGES
        or max(graph.num_detectors, graph.num_observables) > 0xFFFFFFFF
    ):
        return False
    payload = bytearray(_HEADER.pack(b"FQG2", graph.num_edges))
    for edge in graph.edges:
        size = len(edge.observables)
        if len(payload) + _EDGE.size + size * _LABEL.size + 64 > _MAX_BYTES:
            return False
        payload.extend(_EDGE.pack(*edge.detectors, edge.probability, size))
        for label in edge.observables:
            payload.extend(_LABEL.pack(label))
    if len(payload) + 64 > _MAX_BYTES:
        return False
    _publish(path, key, payload)
    return True


def _publish(path: Path, key: bytes, payload: bytes | bytearray) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(key + hashlib.sha256(key + payload).digest() + payload)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _graph_path(root: Path, key: bytes) -> Path:
    return root / "surgery-graphs" / f"{key[0] % _SLOTS:02x}.fqg"


def _cached_graph(
    circuit: stim.Circuit,
    native: bool,
    noise: float,
    build: Callable[[], DecodingGraph],
    *,
    direct: bool = False,
) -> tuple[DecodingGraph | _NativeGraph, bytes | None]:
    """Use a direct-mapped slot. Collisions and concurrent replacement are misses."""
    root = os.environ.get("FQ_SURGERY_CACHE_DIR")
    if not root:
        return build(), None
    key = _key(circuit, native, noise)
    path = _graph_path(Path(root), key)
    graph = _read(path, key, circuit, direct)
    if graph is not None:
        return graph, key
    graph = build()
    if (graph.num_detectors, graph.num_observables) == (
        circuit.num_detectors,
        circuit.num_observables,
    ):
        try:
            if _write(path, key, graph):
                return graph, key
        except OSError:
            # A read-only or full cache should not prevent execution.
            pass
    return graph, None
