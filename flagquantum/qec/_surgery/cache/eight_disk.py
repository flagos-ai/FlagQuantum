"""Versioned disk slots for residual eight-edge projections in a private cache."""

from __future__ import annotations

import hashlib
import math
import os
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np

from flagquantum.qec._surgery.cache import cache_state as metrics
from flagquantum.qec._surgery.certification.eight_bound import _LIMIT, _cdf
from flagquantum.version import __version__

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from flagquantum.qec._surgery.cache.eight_cache import _Key
    from flagquantum.qec._surgery.certification.eight_edge import _Eight

_LAYER = "eight_proofs_disk"
_SLOTS = 4
_HEADER = struct.Struct("<4sId")
_MAX_BYTES = 128 + _HEADER.size + 8 * _LIMIT
# Change the domain when projection, cost proof or record semantics change.
_DOMAIN = b"FlagQuantum/eight-proof/v1\0"


def _identity(key: _Key, tag: bytes) -> bytes:
    import scipy

    if key.native:
        solver = "native-sparse-blossom-v1"
    else:
        import pymatching

        solver = pymatching.__version__

    # Exclude the local epoch and root. Graph records are immutable and
    # ordered. Encode binary64 probabilities without decimal rounding.
    graph = key.graph
    digest = hashlib.sha256(_DOMAIN + tag)
    digest.update(
        repr(
            (
                np.__version__,
                scipy.__version__,
                solver,
                graph.num_detectors,
                graph.num_observables,
                key.edges,
                key.windows,
                key.weight.hex(),
            )
        ).encode()
    )
    for edge in graph.edges:
        digest.update(
            repr((edge.detectors, edge.observables, edge.probability.hex())).encode()
        )
    digest.update(key.totals)
    # Keep the slot encoded in the identity for pruning. Adjacent slots
    # prevent alternating solvers from repeatedly evicting each other.
    placement = hashlib.sha256(key.totals)
    placement.update(repr((key.edges, key.windows)).encode())
    slot = (placement.digest()[0] + int(key.native)) % _SLOTS
    # Reserve the low two bits for placement, keeping 254 fingerprint bits.
    identity = digest.digest()
    return bytes([(identity[0] & 0xFC) | slot]) + identity[1:]


def _record(path: Path, key: bytes | None = None) -> tuple[bytes, bytes, bytes] | None:
    """Verify the complete envelope before use or removal by pruning."""
    try:
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as stream:
            prefix = stream.read(64)
            if len(prefix) != 64:
                raise ValueError
            stored = prefix[:32]
            if key is not None and stored != key:
                metrics.record(_LAYER, "collisions")
                return None
            header = stream.read(_HEADER.size)
            magic, count, fraction = _HEADER.unpack(header)
            if magic != b"FQE1" or not 0 < count <= _LIMIT or not 0 < fraction < 1:
                raise ValueError
            size = _HEADER.size + count * 8
            if os.fstat(stream.fileno()).st_size != size + 128:
                raise ValueError
            stream.seek(64)
            payload = stream.read(size)
            tag = stream.read(64)
            if len(payload) != size or len(tag) != 64 or stream.read(1):
                raise ValueError
            digest = hashlib.sha256(_DOMAIN + stored)
            digest.update(payload)
            digest.update(tag)
            if prefix[32:] != digest.digest():
                raise ValueError
            return stored, payload, tag
    except FileNotFoundError:
        return None
    except OSError:
        if key is not None:
            metrics.record(_LAYER, "read_errors")
    except (ValueError, struct.error):
        if key is not None:
            metrics.record(_LAYER, "invalid_records")
    return None


def _read(path: Path, key: bytes, tag: bytes, eight: _Eight) -> float | None:
    record = _record(path, key)
    if record is None:
        return None
    _, payload, stored_tag = record
    _, _, fraction = _HEADER.unpack_from(payload)
    words = np.frombuffer(payload, dtype="<u2", offset=_HEADER.size).reshape(-1, 4)
    if stored_tag != tag or words.max() >= len(eight.totals):
        metrics.record(_LAYER, "invalid_records")
        return None
    cdf = _cdf(eight, words)
    if not math.isclose(float(cdf[-1]), fraction * eight.weight, rel_tol=1e-8):
        metrics.record(_LAYER, "invalid_records")
        return None
    eight.residual = words
    eight.cdf = cdf
    return float(fraction)


def _write(
    path: Path, key: bytes, tag: bytes, fraction: float, words: NDArray[np.uint16]
) -> None:
    """Write large arrays without assembling a second in-memory record."""
    header = _HEADER.pack(b"FQE1", len(words), fraction)
    data = memoryview(np.ascontiguousarray(words, dtype="<u2")).cast("B")
    digest = hashlib.sha256(_DOMAIN + key + header)
    digest.update(data)
    digest.update(tag)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.parent.is_symlink() or path.is_symlink():
        raise OSError("symlinked proof cache")
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(key + digest.digest() + header)
            stream.write(data)
            stream.write(tag)
        with metrics.publication_lock(path.parent):
            current = metrics.generation(path.parent.parent, __version__, strict=True)
            if metrics.tag(__version__, current) == tag:
                temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_or_build(key: _Key, eight: _Eight, build: Callable[[], float]) -> float:
    if key.root is None:
        return build()
    tag = metrics.tag(__version__, key.generation)
    identity = _identity(key, tag)
    path = key.root / ("surgery-" + _LAYER) / f"{identity[0] % _SLOTS:02x}.fqe"
    with metrics.lookup(_LAYER, path, lambda: _read(path, identity, tag, eight)) as (
        fraction,
        publish,
    ):
        if fraction is not None:
            return fraction
        fraction = build()
        if publish and eight.residual is not None and 0 < fraction < 1:
            try:
                _write(path, identity, tag, fraction, eight.residual)
            except OSError:
                metrics.record(_LAYER, "write_errors")
        return fraction
