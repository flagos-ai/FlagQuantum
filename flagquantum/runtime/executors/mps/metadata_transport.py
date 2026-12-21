"""Tensor-native transport for variable-length distributed MPS metadata."""

from __future__ import annotations

import json
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.compute.local import resolve_platform_device

from ...distributed.flagos_runtime import current_flagos_device
from .packed_report import _MAGIC, _pack_report, _unpack_report


class _ReportDecoder:
    """Reuse decoding only after a full byte comparison, never across scopes.

    A slot retains one payload (at most 64 KiB) and its private decoded
    template. No more than 32 sources are cached. Nested mutable values
    bypass the cache so every returned container belongs to its caller.
    """

    def __init__(self) -> None:
        self._slots: dict[int, tuple[bytes, list[Any]]] = {}
        self.hits = 0
        self.calls = 0

    def decode(self, rank: int, payload: bytearray) -> Any:
        self.calls += 1
        # FQR1 cannot prefix a JSON value. Compare the whole assembled
        # payload, including overflow bytes, before reusing either format.
        parse = _unpack_report if payload.startswith(_MAGIC) else json.loads
        if not 0 <= rank < 32 or len(payload) > 65536:
            return parse(payload)
        cached = self._slots.get(rank)
        if cached is not None and cached[0] == payload:
            self.hits += 1
            parsed = cached[1]
        else:
            parsed = parse(payload)
            if not (
                isinstance(parsed, list)
                and len(parsed) == 3
                and isinstance(parsed[0], list)
                and all(type(width) is int for width in parsed[0])
                and type(parsed[1]) is int
                and isinstance(parsed[2], list)
                and all(
                    isinstance(record, dict)
                    and all(
                        not isinstance(value, (dict, list)) for value in record.values()
                    )
                    for record in parsed[2]
                )
            ):
                return parsed
            self._slots[rank] = (bytes(payload), parsed)
        return [parsed[0].copy(), parsed[1], list(map(dict.copy, parsed[2]))]


_REPORT_DECODER: ContextVar[_ReportDecoder | None] = ContextVar(
    "mps_forward_report_decoder", default=None
)


@contextmanager
def _reuse_forward_reports() -> Iterator[_ReportDecoder]:
    """Scope an exact decoder to repeated forward calls on the same worker."""
    decoder = _ReportDecoder()
    token = _REPORT_DECODER.set(decoder)
    try:
        yield decoder
    finally:
        _REPORT_DECODER.reset(token)
        decoder._slots.clear()


@dataclass
class _ReportStats:
    packed: bool
    encoded: int = 0
    json_rows: int = 0
    decoded: int = 0
    payload_bytes: int = 0
    collective_input_bytes: int = 0


_REPORT_STATS: ContextVar[_ReportStats | None] = ContextVar(
    "mps_forward_report_stats", default=None
)


@contextmanager
def _forward_report_stats(*, packed: bool) -> Iterator[_ReportStats]:
    """Optionally encode scalar records while counting local collective inputs."""
    stats = _ReportStats(packed)
    token = _REPORT_STATS.set(stats)
    try:
        yield stats
    finally:
        _REPORT_STATS.reset(token)


def _collective_device() -> torch.device:
    backend = str(dist.get_backend()).strip().lower()
    if backend == "nccl":
        return resolve_platform_device("cuda")
    if backend == "flagos":
        return current_flagos_device()
    return torch.device("cpu")


def _gather_metadata_rows(
    rows: torch.Tensor, value: torch.Tensor, *, contiguous: bool
) -> None:
    """Gather equal-width vectors into a preallocated rank-major table."""
    if contiguous:
        gather = getattr(dist, "all_gather_single", None)
        if gather is None:
            gather = dist.all_gather_into_tensor
        gather(rows.view(-1), value)
    else:
        dist.all_gather(list(rows.unbind()), value)


def all_gather_json(value: Any, *, contiguous: bool = False) -> tuple[Any, ...]:
    """Gather JSON-compatible metadata without pickle or NumPy."""
    device = _collective_device()
    encoded = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
    local_length = torch.tensor([len(encoded)], dtype=torch.int64, device=device)
    gathered_lengths = local_length.new_empty((dist.get_world_size(), 1))
    _gather_metadata_rows(gathered_lengths, local_length, contiguous=contiguous)
    lengths = gathered_lengths.view(-1).cpu().tolist()
    padded_length = max(lengths)
    # Keep the wire format but avoid constructing one Python integer per byte.
    data = bytearray(padded_length)
    data[: len(encoded)] = encoded
    local_bytes = torch.frombuffer(data, dtype=torch.uint8).to(device)
    received = bytearray(padded_length * len(lengths))
    host = torch.frombuffer(received, dtype=torch.uint8).view(len(lengths), -1)
    buffers = host if device.type == "cpu" else torch.empty_like(host, device=device)
    _gather_metadata_rows(buffers, local_bytes, contiguous=contiguous)
    if buffers is not host:
        host.copy_(buffers)
    return tuple(
        json.loads(received[offset : offset + length])
        for offset, length in zip(
            range(0, len(received), padded_length), lengths, strict=True
        )
    )


def _gather_forward_report(
    metrics: torch.Tensor, value: Any, *, capacity: int, contiguous: bool
) -> tuple[torch.Tensor, tuple[Any, ...]]:
    """Gather fixed metric bits, byte lengths and a bounded report prefix together.

    Capacity depends only on shared circuit metadata. Every rank reads the
    same length table before deciding whether to gather the remaining bytes.
    """
    if (
        metrics.ndim != 1
        or metrics.dtype != torch.int64
        or capacity < 1
        or capacity % 8
    ):
        raise ValueError("Expected int64 vector and positive 8-byte aligned capacity")
    world = dist.get_world_size()
    stats = _REPORT_STATS.get()
    encoded = _pack_report(value) if stats and stats.packed else None
    if encoded is None:
        encoded = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
        if stats:
            stats.json_rows += 1
    elif stats:
        stats.encoded += 1
    header = metrics.numel() * 8
    start = header + 8
    stride = start + capacity
    # The length shares the native int64 representation of the metric fields.
    local = bytearray(stride)
    struct.pack_into("=q", local, header, len(encoded))
    local[start : start + min(capacity, len(encoded))] = encoded[:capacity]
    packet = torch.frombuffer(local, dtype=torch.uint8).to(
        metrics.device, non_blocking=True
    )
    packet[:header].copy_(metrics.view(torch.uint8))

    def gather(row: torch.Tensor) -> tuple[bytearray, torch.Tensor]:
        data = bytearray(world * row.numel())
        host = torch.frombuffer(data, dtype=torch.uint8).view(world, -1)
        table = (
            host
            if row.device.type == "cpu"
            else torch.empty_like(host, device=row.device)
        )
        _gather_metadata_rows(table, row, contiguous=contiguous)
        if table is not host:
            host.copy_(table)
        return data, host

    data, table = gather(packet)
    fields = table[:, :start].view(torch.int64)
    lengths = fields[:, -1].tolist()
    extra = max(lengths) - capacity
    if extra > 0:
        tail = bytearray(extra)
        tail[: max(0, len(encoded) - capacity)] = encoded[capacity:]
        remote, _ = gather(torch.frombuffer(tail, dtype=torch.uint8).to(metrics.device))
    if stats:
        stats.payload_bytes += len(encoded)
        stats.collective_input_bytes += stride + max(0, extra)
    decoder = _REPORT_DECODER.get()
    reports = []
    for rank, length in enumerate(lengths):
        offset = rank * stride + start
        payload = data[offset : offset + min(length, capacity)]
        if length > capacity:
            payload.extend(remote[rank * extra : rank * extra + length - capacity])
        packed = payload.startswith(_MAGIC)
        if decoder is not None:
            reports.append(decoder.decode(rank, payload))
        else:
            reports.append(_unpack_report(payload) if packed else json.loads(payload))
        if packed and stats:
            stats.decoded += 1
    return fields[:, :-1], tuple(reports)
