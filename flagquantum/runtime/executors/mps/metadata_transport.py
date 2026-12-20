"""Tensor-native transport for variable-length distributed MPS metadata."""

from __future__ import annotations

import json
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.compute.local import resolve_platform_device

from ...distributed.flagos_runtime import current_flagos_device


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
