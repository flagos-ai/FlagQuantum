"""Immutable gate bytes for paired forward measurements on different hosts."""

from __future__ import annotations

import hashlib
import struct
import zlib
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from benchmarks.mps_forward_parity import Case, Gate

FIXTURE = Path(__file__).parent / "fixtures" / "mps_forward_v1.zlib"
SHA256 = "94996935517936c14ce7c9f63e095b96cc4efaa79e6682540777168e1e3a28cb"


def _decode(packed: bytes) -> dict[str, bytes]:
    # Authenticate the checked-in archive before decoding lengths or inflating.
    if hashlib.sha256(packed).hexdigest() != SHA256:
        raise ValueError("Unexpected frozen MPS input archive")
    raw = zlib.decompress(packed)
    if not raw.startswith(b"FQMPS1\0"):
        raise ValueError("Unknown MPS input version")
    offset = 7
    entries = {}
    while offset < len(raw):
        length, count = struct.unpack_from("<BI", raw, offset)
        offset += 5
        name = raw[offset : offset + length].decode("ascii")
        offset += length
        start = offset
        for _ in range(count):
            _, second = struct.unpack_from("<HH", raw, offset)
            offset += 4 + (32 if second == 65535 else 128)
        if name in entries or offset > len(raw):
            raise ValueError("Invalid frozen MPS gate record")
        entries[name] = raw[start:offset]
    return entries


@lru_cache(maxsize=1)
def _records() -> dict[str, bytes]:
    return _decode(FIXTURE.read_bytes())


def frozen_gates(case: Case) -> list[Gate]:
    """Materialize fresh, writable complex64 operators outside timing."""
    raw = _records().get(case.name)
    if raw is None:
        raise ValueError(f"No frozen input for {case.name}")
    gates: list[Gate] = []
    offset = 0
    while offset < len(raw):
        first, second = struct.unpack_from("<HH", raw, offset)
        offset += 4
        wires = (first,) if second == 65535 else (first, second)
        side = 2 ** len(wires)
        values = np.frombuffer(raw, dtype="<c8", count=side * side, offset=offset)
        offset += values.nbytes
        matrix = torch.from_numpy(
            values.astype(np.complex64, copy=True).reshape(side, side)
        )
        gates.append((wires, matrix))
    return gates
