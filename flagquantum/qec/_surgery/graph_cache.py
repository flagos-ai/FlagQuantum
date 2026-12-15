"""Opt-in, bounded disk cache of generated surgery decoding graphs."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge
from flagquantum.version import __version__

if TYPE_CHECKING:
    import stim

# Bump when changing the graph compiler semantics or record layout.
_SCHEMA = 1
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


def _read(path: Path, key: bytes, circuit: stim.Circuit) -> DecodingGraph | None:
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
        rows = json.loads(payload)
        if not isinstance(rows, list) or len(rows) > _MAX_EDGES:
            return None
        edges = tuple(
            DecodingGraphEdge((i, j), probability, tuple(labels))
            for i, j, probability, labels in rows
        )
        # Derive allocation dimensions from the live circuit, never the file.
        return DecodingGraph(circuit.num_detectors, circuit.num_observables, edges)
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        return None


def _write(path: Path, key: bytes, graph: DecodingGraph) -> None:
    if graph.num_edges > _MAX_EDGES:
        return
    payload = json.dumps(
        [(*edge.detectors, edge.probability, edge.observables) for edge in graph.edges],
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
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
) -> DecodingGraph:
    """Use a direct-mapped slot. Collisions and concurrent replacement are misses."""
    root = os.environ.get("FQ_SURGERY_CACHE_DIR")
    if not root:
        return build()
    key = _key(circuit, native, noise)
    path = Path(root) / "surgery-graphs" / f"{key[0] % _SLOTS:02x}.fqg"
    graph = _read(path, key, circuit)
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
