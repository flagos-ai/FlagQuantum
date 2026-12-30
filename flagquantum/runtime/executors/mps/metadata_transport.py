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


def _gather_equal_rows(
    rows: torch.Tensor,
    value: torch.Tensor,
    group: dist.ProcessGroup | None,
    world_size: int,
) -> None:
    """Collect flat metadata or padded owner rows in process-group order."""
    # Small Gloo gathers spend more time progressing through peers than
    # copying the row. Send one identical slice directly to each peer.
    # Equal row widths give every rank the same bounded scratch size.
    if (
        value.device.type == "cpu"
        and 4 <= world_size <= 8
        and rows.nbytes <= 512 * 1024
        and value.dtype in (torch.uint8, torch.int64, torch.float32, torch.float64)
        and dist.get_backend(group) == "gloo"
    ):
        dist.all_to_all_single(rows, value.repeat(world_size), group=group)
    else:
        gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        gather(rows, value, group=group)


def _gather_byte_rows(
    payload: bytearray,
    *,
    device: torch.device,
    group: dist.ProcessGroup | None,
    world_size: int,
) -> bytearray:
    """Gather equal-width rows with one host read for the whole group."""
    value = torch.frombuffer(payload, dtype=torch.uint8).to(device, non_blocking=True)
    received = bytearray(len(payload) * world_size)
    host = torch.frombuffer(received, dtype=torch.uint8)
    rows = host if device.type == "cpu" else torch.empty_like(host, device=device)
    _gather_equal_rows(rows, value, group, world_size)
    if rows is not host:
        host.copy_(rows)
    return received


_FRAME_BYTES = 256
_LENGTH_BYTES = 8
_INLINE_BYTES = _FRAME_BYTES - _LENGTH_BYTES


def all_gather_json(
    value: Any, *, process_group: object | None = None
) -> tuple[Any, ...]:
    """Gather short JSON messages in one collective, longer ones in two."""
    group = _resolve_process_group(process_group)
    world_size = int(dist.get_world_size(group))
    encoded = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if world_size == 1:
        return (json.loads(encoded),)
    device = _collective_device(group)
    frame = bytearray(_FRAME_BYTES)
    frame[:_LENGTH_BYTES] = len(encoded).to_bytes(_LENGTH_BYTES, "little")
    frame[_LENGTH_BYTES : _LENGTH_BYTES + len(encoded)] = encoded[:_INLINE_BYTES]
    frames = _gather_byte_rows(frame, device=device, group=group, world_size=world_size)
    offsets = range(0, len(frames), _FRAME_BYTES)
    lengths = [int.from_bytes(frames[i : i + _LENGTH_BYTES], "little") for i in offsets]
    # All ranks use the same maximum, including those whose message fit.
    width = max(lengths) - _INLINE_BYTES
    tails = bytearray()
    if width > 0:
        tail = bytearray(width)
        tail[: max(0, len(encoded) - _INLINE_BYTES)] = encoded[_INLINE_BYTES:]
        tails = _gather_byte_rows(
            tail, device=device, group=group, world_size=world_size
        )
    result = []
    for rank, length in enumerate(lengths):
        start = rank * _FRAME_BYTES + _LENGTH_BYTES
        data = frames[start : start + min(length, _INLINE_BYTES)]
        if length > _INLINE_BYTES:
            pos = rank * width
            data.extend(memoryview(tails)[pos : pos + length - _INLINE_BYTES])
        result.append(json.loads(data))
    return tuple(result)
