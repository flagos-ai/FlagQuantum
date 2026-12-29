"""Tensor-native transport for variable-length distributed MPS metadata."""

from __future__ import annotations

import json
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.compute.local import resolve_platform_device

from ...distributed.flagos_runtime import current_flagos_device
from ...distributed.scope_state import _resolve_process_group


def _collective_device(process_group: object | None = None) -> torch.device:
    group = _resolve_process_group(process_group)
    backend = (
        str(dist.get_backend(group) if dist.is_initialized() else "gloo")
        .strip()
        .lower()
    )
    if backend == "nccl":
        return resolve_platform_device("cuda")
    if backend == "flagos":
        return current_flagos_device()
    return torch.device("cpu")


def all_gather_json(
    value: Any, *, process_group: object | None = None
) -> tuple[Any, ...]:
    """Gather JSON-compatible metadata without pickle or NumPy."""
    group = _resolve_process_group(process_group)
    device = _collective_device(group)
    world_size = int(dist.get_world_size(group))
    encoded = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
    local_length = torch.tensor([len(encoded)], dtype=torch.int64, device=device)
    gathered_lengths = [torch.empty_like(local_length) for _ in range(world_size)]
    dist.all_gather(gathered_lengths, local_length, group=group)
    lengths = torch.cat(gathered_lengths).tolist()
    width = max(lengths)
    # JSON always has at least one byte. Stage padded rows as writable buffers
    # so neither encoding nor decoding builds a Python integer per byte.
    padded = bytearray(width)
    padded[: len(encoded)] = encoded
    local_bytes = torch.frombuffer(padded, dtype=torch.uint8).to(
        device, non_blocking=True
    )
    received = bytearray(width * world_size)
    host = torch.frombuffer(received, dtype=torch.uint8).view(world_size, width)
    rows = host if device.type == "cpu" else torch.empty_like(host, device=device)
    dist.all_gather(list(rows.unbind()), local_bytes, group=group)
    if rows is not host:
        host.copy_(rows)
    return tuple(
        json.loads(received[rank * width : rank * width + length])
        for rank, length in enumerate(lengths)
    )
