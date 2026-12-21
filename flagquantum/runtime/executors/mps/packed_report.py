"""Lossless representation for the frequent scalar MPS forward report fields."""

from __future__ import annotations

import struct
from typing import Any

_MAGIC = b"FQR1"
_HEADER = struct.Struct("<4sIIQ")
_RECORD = struct.Struct("<IIIBIdd")
_FIELDS = frozenset(
    (
        "bond",
        "rank",
        "original_rank",
        "method",
        "discarded_weight",
        "source",
        "gradient_method",
        "singular_value_gap",
        "boundary_bucket_size",
    )
)
_REQUIRED = frozenset(
    ("bond", "rank", "original_rank", "method", "discarded_weight", "source")
)
_METHODS = ("svd", "qr", "controlled_expansion")
_SOURCES = ("rank_local_gate", "rank_boundary_gate")


def _pack_report(value: Any) -> bytes | None:
    """Return None for other schemas so their JSON behavior is unchanged."""
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        return None
    widths, footprint, records = value
    if (
        not isinstance(widths, list)
        or not isinstance(records, list)
        or type(footprint) is not int
        or not 0 <= footprint < 2**64
        or not all(type(w) is int and 0 <= w < 2**32 for w in widths)
    ):
        return None
    data = bytearray(_HEADER.size + 4 * len(widths) + _RECORD.size * len(records))
    _HEADER.pack_into(data, 0, _MAGIC, len(widths), len(records), footprint)
    struct.pack_into(f"<{len(widths)}I", data, _HEADER.size, *widths)
    pos = _HEADER.size + 4 * len(widths)
    for r in records:
        if type(r) is not dict or not _REQUIRED <= r.keys() <= _FIELDS:
            return None
        method = r["method"]
        source = r["source"]
        weight = r["discarded_weight"]
        gap = r.get("singular_value_gap", 0.0)
        bucket = r.get("boundary_bucket_size", 0)
        if (
            type(weight) is not float
            or type(gap) is not float
            or type(method) is not str
            or method not in _METHODS
            or type(source) is not str
            or source not in _SOURCES
            or r.get("gradient_method", "none") != "none"
            or any(
                type(i) is not int or not 0 <= i < 2**32
                for i in (r["bond"], r["rank"], r["original_rank"], bucket)
            )
        ):
            return None
        flags = (
            _METHODS.index(method)
            | (_SOURCES.index(source) << 2)
            | (("gradient_method" in r) << 3)
            | (("singular_value_gap" in r) << 4)
            | (("boundary_bucket_size" in r) << 5)
        )
        _RECORD.pack_into(
            data,
            pos,
            r["bond"],
            r["rank"],
            r["original_rank"],
            flags,
            bucket,
            weight,
            gap,
        )
        pos += _RECORD.size
    return bytes(data)


def _unpack_report(payload: bytearray) -> list[Any]:
    """Restore independent dictionaries in the same key order as sorted JSON."""
    if len(payload) < _HEADER.size:
        raise ValueError("Truncated MPS report header")
    magic, count, nrecords, size = _HEADER.unpack_from(payload)
    start = _HEADER.size + count * 4
    if magic != _MAGIC or start + nrecords * _RECORD.size != len(payload):
        raise ValueError("Invalid MPS report size or format")
    widths = list(struct.unpack_from(f"<{count}I", payload, _HEADER.size))
    records = []
    for bond, rank, original, flags, bucket, weight, gap in _RECORD.iter_unpack(
        memoryview(payload)[start:]
    ):
        if flags >= 64 or flags & 3 == 3:
            raise ValueError("Invalid MPS report flags")
        record: dict[str, Any] = {"bond": bond}
        if flags & 32:
            record["boundary_bucket_size"] = bucket
        record["discarded_weight"] = weight
        if flags & 8:
            record["gradient_method"] = "none"
        record["method"] = _METHODS[flags & 3]
        record["original_rank"] = original
        record["rank"] = rank
        if flags & 16:
            record["singular_value_gap"] = gap
        record["source"] = _SOURCES[(flags >> 2) & 1]
        records.append(record)
    return [widths, size, records]
