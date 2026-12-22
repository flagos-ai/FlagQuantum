"""Immutable gate bytes for paired forward measurements on different hosts."""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from benchmarks.mps_forward_parity import Case, Gate

FIXTURE = Path(__file__).parent / "fixtures" / "mps_forward_v1.zlib"
SHA256 = "94996935517936c14ce7c9f63e095b96cc4efaa79e6682540777168e1e3a28cb"
DOUBLE_SHA256 = "3ecfecb7ee5c204c2fc6ab458cb0198794afc9caab0a5d491d097ac284c10f0b"
ROUTING_SHA256 = "29fddc25ba4524f24c88da6914a5ae24d286fd657cb9cf54cdf5f14ec8dd30d2"
SWEEP_SHA256 = "cb7cdd96fd948c2ec1927d2dc0ba1a03541c290291ba179348355ad2d329dc0a"


def archive_digest(suite: str) -> str:
    """Use the separate immutable archive associated with each trial."""
    if suite == "routing":
        return ROUTING_SHA256
    return SWEEP_SHA256 if suite == "sweep" else SHA256


def _decode(
    packed: bytes, expected: str = SHA256, *, double: bool = False
) -> dict[str, bytes]:
    # Authenticate the checked-in archive before decoding lengths or inflating.
    if hashlib.sha256(packed).hexdigest() != expected:
        raise ValueError("Unexpected frozen MPS input archive")
    raw = zlib.decompress(packed)
    if not raw.startswith(b"FQMPS2\0" if double else b"FQMPS1\0"):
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
            offset += 4 + (32 if second == 65535 else 128) * (2 if double else 1)
        if name in entries or offset > len(raw):
            raise ValueError("Invalid frozen MPS gate record")
        entries[name] = raw[start:offset]
    return entries


@lru_cache(maxsize=1)
def _records() -> dict[str, bytes]:
    return _decode(FIXTURE.read_bytes())


def frozen_gates(case: Case) -> list[Gate]:
    """Materialize fresh, writable complex64 operators outside timing."""
    return _materialize(case, _records())


@lru_cache(maxsize=1)
def _double_records() -> dict[str, bytes]:
    packed = FIXTURE.with_name("mps_double_v1.zlib").read_bytes()
    return _decode(packed, DOUBLE_SHA256, double=True)


def double_gates(case: Case) -> list[Gate]:
    """Replay native complex128 inputs without promoting single-precision gates."""
    return _materialize(case, _double_records(), double=True)


def _materialize(
    case: Case, records: dict[str, bytes], *, double: bool = False
) -> list[Gate]:
    raw = records.get(case.name)
    if raw is None:
        raise ValueError(f"No frozen input for {case.name}")
    gates: list[Gate] = []
    offset = 0
    while offset < len(raw):
        first, second = struct.unpack_from("<HH", raw, offset)
        offset += 4
        wires = (first,) if second == 65535 else (first, second)
        side = 2 ** len(wires)
        values = np.frombuffer(
            raw, dtype="<c16" if double else "<c8", count=side * side, offset=offset
        )
        offset += values.nbytes
        matrix = torch.from_numpy(
            values.astype(np.complex128 if double else np.complex64, copy=True).reshape(
                side, side
            )
        )
        gates.append((wires, matrix))
    return gates


RECEIVE_SHA256 = "9547efd6c270b771d9aa63afbfc4f109a0bdb73d520f707f8ac085a1a5d8c4f8"
POLAR_SHA256 = "43eae22bd3192638dfc901e4ffde6b4d760e74e2b03d25f91e1e75aa46861b09"


@lru_cache(maxsize=1)
def _routing_records() -> dict[str, bytes]:
    data = FIXTURE.with_name("mps_routing_v1.zlib").read_bytes()
    return _decode(data, ROUTING_SHA256)


def _routing_case(case: Case) -> bool:
    # python -m constructs __main__.Case, distinct from the imported dataclass.
    # Match the full archive key including family, width, depth, cap and seed.
    from benchmarks.mps_forward_parity import ROUTING_CASES

    return any(case.name == entry.name for entry in ROUTING_CASES)


def trial_gates(case: Case) -> list[Gate]:
    """Replay the trial archive, including controls that change only the cap."""
    from benchmarks.mps_forward_parity import PRECISION_CASES

    if _routing_case(case):
        return _materialize(case, _routing_records())

    if case.family == "sweep":
        data = FIXTURE.with_name("mps_sweep_v1.zlib").read_bytes()
        return _materialize(case, _decode(data, SWEEP_SHA256))

    for small, large in zip(PRECISION_CASES[::2], PRECISION_CASES[1::2], strict=True):
        if case.name == large.name:
            return frozen_gates(small)
    return frozen_gates(case)


_WEAK_INPUTS = {
    (10, 16, 302): "0557425c2304cef9e5f6868de535e11f5f17a6c4e44f82d88edd7f6581d4177d",
    (14, 64, 777): "0c0c48e5ae95232b22d5fb669fff31a5e2f840ee291c390e3c12bb7befdfd35d",
}


def _weak_gates(case: Case, archive: str) -> list[Gate]:
    """Read the shared rotation stream in layer order, growing by 64 sites per rank."""
    packed = FIXTURE.with_name(f"mps_weak_{case.seed}_v1.zlib").read_bytes()
    if hashlib.sha256(packed).hexdigest() != archive:
        raise ValueError("Invalid weak scaling rotation archive")
    raw = zlib.decompress(packed)
    if len(raw) != 4096 * case.depth * 16:
        raise ValueError("Invalid weak scaling rotation count")
    # Each RZ @ RY has second row (-conj(b), conj(a)). Store the exact
    # complex64 top row to avoid regenerating trigonometric values per host.
    count = case.wires * case.depth
    top = np.frombuffer(raw, dtype="<c8", count=count * 2).reshape(count, 2)
    matrices = np.empty((count, 2, 2), dtype=np.complex64)
    matrices[:, 0] = top
    matrices[:, 1, 0] = -top[:, 1].conj()
    matrices[:, 1, 1] = top[:, 0].conj()
    layers = torch.from_numpy(matrices).view(case.depth, case.wires, 2, 2)
    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    gates: list[Gate] = []
    for d, layer in enumerate(layers):
        gates.extend(((q,), m) for q, m in enumerate(layer))
        gates.extend(((q, q + 1), cx) for q in range(d % 2, case.wires - 1, 2))
    return gates


def sharded_gates(case: Case) -> tuple[list[Gate], dict[str, str]]:
    from benchmarks.mps_forward_parity import gate_digest

    # The exact and capped exchange comparisons must replay identical gates.
    if case.name in ("brickwork-1024-10-32-302", "brickwork-1024-10-32-303"):
        case = replace(case, cap=16)
    weak_key = (case.depth, case.cap, case.seed)
    if (
        case.family == "brickwork"
        and case.wires in (64, 128, 256, 512, 1024, 2048, 4096)
        and weak_key in _WEAK_INPUTS
        and case.name not in ("brickwork-512-10-16-302", "brickwork-1024-10-16-302")
    ):
        archive = _WEAK_INPUTS[weak_key]
        gates = _weak_gates(case, archive)
    elif case.name == "brickwork-1024-10-16-303":
        archive = RECEIVE_SHA256
        packed = FIXTURE.with_name("mps_receive_303.zlib").read_bytes()
        gates = _materialize(case, _decode(packed, archive))
    elif case.name == "brickwork-512-10-32-303":
        archive = POLAR_SHA256
        packed = FIXTURE.with_name("mps_polar_303.zlib").read_bytes()
        gates = _materialize(case, _decode(packed, archive))
    else:
        archive = ROUTING_SHA256 if _routing_case(case) else archive_digest(case.family)
        gates = trial_gates(case)
    return gates, dict(input_archive_sha256=archive, gate_sha256=gate_digest(gates))


def audit_sharded_inputs(
    case: Case, row: dict, baseline: dict, *, same_case: bool = True
) -> list[Gate] | None:
    """Validate each rank and return archived gates, or None for legacy rows."""

    keys = {"gate_sha256", "input_archive_sha256"}

    def metadata(r: dict) -> dict:
        return {k: r[k] for k in keys if k in r}

    actual = metadata(row)
    if bool(actual) != bool(metadata(baseline)) or (
        same_case and actual != metadata(baseline)
    ):
        raise ValueError("Mismatched MPS input baseline")
    if any(metadata(rank) != actual for rank in row["rank_ownership"]):
        raise ValueError("Mismatched MPS input on rank")
    if not actual:
        return None
    gates, expected = sharded_gates(case)
    if actual != expected:
        raise ValueError("Invalid frozen MPS input")
    return gates


UPDATES_SHA256 = "b1abe068516e3695fe1ced4c43457e244e7acc5d42ff8970299b1ddc49131db1"


def update_cases(*, calibration: bool = False):
    """Yield fixed-topology parameter updates in resident-plan replay order.

    Return the parameter seed separately from the topology case. Only the
    gate values vary within a plan. The 24 calibration inputs are separate
    from the 32 evaluation inputs and never enter their speed aggregate.
    """
    from dataclasses import replace

    from benchmarks.mps_mutable_forward import control_cases

    packed = FIXTURE.with_name("mps_updates_v1.zlib").read_bytes()
    records = _decode(packed, UPDATES_SHA256)
    start, count = (48100, 24) if calibration else (52100, 32)
    for parity, (source, case) in enumerate(control_cases()[:2]):
        wires = [w for w, _ in trial_gates(source)]
        for seed in range(start + parity, start + count, 2):
            gates = _materialize(replace(case, seed=seed), records)
            if [w for w, _ in gates] != wires:
                raise ValueError("Parameter update changed topology")
            yield seed, case, gates
