"""Opt-in, bounded disk cache of generated surgery decoding graphs."""

from __future__ import annotations

import hashlib
import os
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, Protocol

from flagquantum.qec._surgery.cache import cache_state as metrics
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


def _key(
    circuit: stim.Circuit, native: bool, noise: float, *, token: bytes | None = None
) -> bytes:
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
        + (
            metrics.generation(metrics.directory(), __version__)
            if token is None
            else token
        )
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
    payload: bytes = field(repr=False, compare=False)

    def materialize(self) -> DecodingGraph:
        """Expose the same immutable edges for structural proofs."""
        graph = _decode(self.payload, self, direct=False)
        assert isinstance(graph, DecodingGraph)
        return graph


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
            _sparse_blossom = import_module("flagquantum.qec.decoders._sparse_blossom")
            load = _sparse_blossom.load_topology
        except (ImportError, AttributeError):
            pass
        else:
            return _NativeGraph(n, m, count, load(n, m, payload), payload)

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


# Domain separation keeps untagged legacy hits readable without mistaking
# the end of an old payload for release metadata.
_DOMAIN = b"FQ-surgery-tag-v1"
_TAG_SIZE = 64


def _record(path: Path, key: bytes | None = None) -> tuple[bytes, bytes, bytes] | None:
    layer = "graphs" if path.suffix == ".fqg" else "templates"
    try:
        if not path.is_file() or path.is_symlink():
            return None
        with path.open("rb") as stream:
            data = stream.read(_MAX_BYTES + 1)
    except FileNotFoundError:
        return None
    except OSError:
        if key is not None:
            metrics.record(layer, "read_errors")
        return None
    if not 64 <= len(data) <= _MAX_BYTES:
        if key is not None:
            metrics.record(layer, "invalid_records")
        return None
    if key is not None and data[:32] != key:
        metrics.record(layer, "collisions")
        return None
    stored, checksum, payload = data[:32], data[32:64], data[64:]
    if (
        len(payload) >= _TAG_SIZE
        and hashlib.sha256(_DOMAIN + stored + payload).digest() == checksum
    ):
        return stored, payload[:-_TAG_SIZE], payload[-_TAG_SIZE:]
    if hashlib.sha256(stored + payload).digest() == checksum:
        return stored, payload, b""
    if key is not None:
        metrics.record(layer, "invalid_records")
    return None


def _read_record(path: Path, key: bytes) -> bytes | None:
    record = _record(path, key)
    return record[1] if record else None


def _read(
    path: Path, key: bytes, circuit: _Shape, direct: bool = False
) -> DecodingGraph | _NativeGraph | None:
    graph = None
    payload = _read_record(path, key)
    if payload is not None:
        try:
            graph = _decode(payload, circuit, direct)
        except (ValueError, struct.error):
            metrics.record("graphs", "invalid_records")
    return graph


def _write(path: Path, key: bytes, graph: DecodingGraph, tag: bytes) -> bool:
    if (
        graph.num_edges > _MAX_EDGES
        or max(graph.num_detectors, graph.num_observables) > 0xFFFFFFFF
    ):
        return False
    payload = bytearray(_HEADER.pack(b"FQG2", graph.num_edges))
    for edge in graph.edges:
        size = len(edge.observables)
        if len(payload) + _EDGE.size + size * _LABEL.size + 64 + _TAG_SIZE > _MAX_BYTES:
            return False
        payload.extend(_EDGE.pack(*edge.detectors, edge.probability, size))
        for label in edge.observables:
            payload.extend(_LABEL.pack(label))
    if len(payload) + 64 + _TAG_SIZE > _MAX_BYTES:
        return False
    _publish(path, key, payload, tag)
    return True


def _publish(
    path: Path, key: bytes, payload: bytes | bytearray, tag: bytes = b""
) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            body = payload + tag
            domain = _DOMAIN if tag else b""
            stream.write(key + hashlib.sha256(domain + key + body).digest() + body)
        with metrics.publication_lock(path.parent):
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
    """Reuse a validated graph or coordinate publication in its direct-mapped slot."""
    root = os.environ.get("FQ_SURGERY_CACHE_DIR")
    if not root or 64 + _TAG_SIZE + _HEADER.size > _MAX_BYTES:
        return build(), None
    token = metrics.generation(Path(root), __version__)
    key = _key(circuit, native, noise, token=token)
    path = _graph_path(Path(root), key)
    with metrics.lookup("graphs", path, lambda: _read(path, key, circuit, direct)) as (
        graph,
        publish,
    ):
        if graph is not None:
            assert isinstance(graph, (DecodingGraph, _NativeGraph))
            return graph, key
        built = build()
        if publish and (built.num_detectors, built.num_observables) == (
            circuit.num_detectors,
            circuit.num_observables,
        ):
            try:
                if _write(path, key, built, metrics.tag(__version__, token)):
                    return built, key
            except OSError:
                metrics.record("graphs", "write_errors")
        return built, None
