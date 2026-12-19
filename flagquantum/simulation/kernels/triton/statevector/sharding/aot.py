"""Verified, context-local launches of optional shard cubins."""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from typing import TYPE_CHECKING

from .. import runtime_tile_aot as aot
from ..aot import catalog, validation
from ..aot import launch as cuda_launch
from ..aot.launch import _launch
from .batch import recording

if TYPE_CHECKING:
    from pathlib import Path

    import torch


# Private to a single synchronous forward sweep on one device and stream.
Functions = dict[str, ctypes.c_void_p | None]


def _enabled() -> bool:
    return os.getenv("FQ_STATEVECTOR_SHARD_AOT", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


@lru_cache(maxsize=128)
def _function(
    directory: Path,
    device: torch.device,
    arch: int,
    context: int,
    kind: catalog.ArtifactKind,
) -> ctypes.c_void_p | None:
    binary = validation._source_binary(directory, kind, arch)
    if binary is None:
        return None
    functions = aot._load_on_device(device, ((binary, catalog._ARTIFACTS[kind][1]),))
    return functions[0] if functions else None


def function(
    device: torch.device, kind: catalog.ArtifactKind, cache: Functions | None = None
) -> ctypes.c_void_p | None:
    if cache is None:
        return _resolve(device, kind)
    if kind not in cache:
        cache[kind] = _resolve(device, kind)
    return cache[kind]


def _resolve(
    device: torch.device, kind: catalog.ArtifactKind
) -> ctypes.c_void_p | None:
    if device.type != "cuda" or not _enabled():
        return None
    directory = validation._artifact_directory(os.getenv("FQ_TRITON_AOT_DIRECTORY"))
    arch = aot._device_arch(device)
    if (
        arch is None
        or not validation._artifact_present(
            directory, validation._artifact_name(kind, arch)
        )
        or aot._jit_requested()
        or not (aot._can_skip_triton_import() or aot._triton_allows_aot())
    ):
        return None
    context = aot.matrix_context(device)
    return (
        None if context is None else _function(directory, device, arch, context, kind)
    )


def launch(
    kind: catalog.ArtifactKind,
    tensors: tuple[torch.Tensor, ...],
    scalars: tuple[int, ...],
    grid: int,
    cache: Functions | None = None,
) -> bool:
    batch = recording.get()
    if batch is not None:
        grid = batch.launch_grid(kind, grid)
    state = tensors[0]
    if (
        state.ndim != 2
        or state.shape[0] != 1
        or state.numel() < 2048
        or state.numel() > 1 << 30
        or state.numel().bit_count() != 1
    ):
        return False
    fn = function(state.device, kind, cache)
    if fn is None or any(
        t.data_ptr() % 16 or not t.is_contiguous() or t.device != state.device
        for t in tensors
    ):
        return False
    if kind == "factor-bridge":
        counts = (8, 4)
    else:
        counts = catalog.SHARD_ABI[kind][-2:]
    if counts != (len(tensors), len(scalars)):
        raise ValueError("shard kernel argument count does not match ABI")
    if batch is not None:
        batch.append(fn, kind, tensors, scalars, grid)
    _launch(
        fn,
        tensors,
        scalars,
        grid,
        catalog.THREADS,
        shared_bytes=catalog._FACTOR_SHARED[kind],
    )
    return True


def launch_word(
    state: torch.Tensor,
    bits: tuple[int, ...],
    product: torch.Tensor,
    cache: Functions | None = None,
) -> bool:
    if (
        len(set(bits)) != 4
        or len(bits) != 4
        or min(bits) < 0
        or max(bits) >= state.numel().bit_length() - 1
        or product.shape != (16, 16)
        or product.dtype != state.dtype
    ):
        raise ValueError("invalid four-axis shard product")
    return launch(
        "shard-word",
        (state, product),
        cuda_launch.pack_factor_bits(bits),
        state.numel() // 1024,
        cache,
    )


def missing_variants(device: torch.device) -> frozenset[int]:
    """Report absent manifests for scoring. Launch verifies the binary independently."""
    arch = aot._device_arch(device)
    if arch is None or aot._jit_requested() or not _enabled():
        return frozenset(range(1, 10))
    directory = validation._artifact_directory(os.getenv("FQ_TRITON_AOT_DIRECTORY"))
    kinds: tuple[catalog.ArtifactKind, ...] = (
        "shard-single",
        "shard-tile2",
        "shard-tile3",
        "shard-tile4",
        "shard-tile5",
        "shard-tile6",
        "shard-tile7",
        "shard-tile8",
        "factor-bridge",
    )
    return frozenset(
        i
        for i, k in enumerate(kinds, 1)
        if not validation._artifact_present(
            directory, validation._artifact_name(k, arch)
        )
    )


def receive_slice(
    fn: ctypes.c_void_p,
    state: torch.Tensor,
    incoming: torch.Tensor,
    matrix: torch.Tensor,
    *,
    bit_position: int,
    exchanged_bit_value: int,
) -> None:
    """Restrict the transpose grid to a slice of both amplitude planes."""
    half = 1 << bit_position
    if (
        state.shape != (2, incoming.numel())
        or state.stride() != (half, 1)
        or incoming.numel() * 2 != half
        or incoming.numel() % 256
    ):
        raise ValueError("invalid transpose plane slice")
    _launch(
        fn,
        (state, incoming, matrix),
        (2 * half, bit_position, exchanged_bit_value),
        incoming.numel() // 256,
        catalog.THREADS,
    )


def receive_cx(
    fn: ctypes.c_void_p,
    state: torch.Tensor,
    incoming: torch.Tensor,
    matrix: torch.Tensor,
    rank: int,
    target: int,
) -> None:
    """One quartet per lane. A pipeline slice keeps the full plane stride."""
    half = state.stride(0) if state.shape[0] == 2 else state.numel() // 2
    if (
        incoming.numel() * 2 != state.numel()
        or not 0 <= target < incoming.numel().bit_length() - 1
    ):
        raise ValueError("receive tile crosses a CX target")
    _launch(
        fn,
        (state, incoming, matrix),
        (half, rank, target),
        state.numel() // 1024,
        catalog.THREADS,
    )


def receive_joint(
    fn: ctypes.c_void_p,
    state: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    matrices: tuple[torch.Tensor, ...],
    flip: int,
) -> None:
    """Assemble one complete butterfly per lane from two scratch buffers."""
    size = state.numel() >> len(matrices)
    _launch(
        fn,
        (state, first, second, *matrices),
        (size, flip),
        size // 128,
        catalog.THREADS,
    )


def move_joint_sectors(
    state: torch.Tensor,
    staging: torch.Tensor,
    *,
    count: int,
    patterns: int,
    positions: tuple[int, ...],
    pack: bool,
    cache: Functions | None = None,
) -> bool:
    """Move a wave of sectors in descending physical bit order."""
    width = len(positions)
    n = state.numel()
    if (
        state.device.type != "cuda"
        or width not in (2, 3)
        or not 0 < count < 1 << width
        or n.bit_count() != 1
        or n > 1 << 30
        or n >> width < 256
        or positions != tuple(sorted(set(positions), reverse=True))
        or positions[-1] < 0
        or positions[0] >= n.bit_length() - 1
        or staging.device != state.device
        or staging.numel() != (n >> width) * count
        or any(
            t.element_size() != 8 or not t.is_contiguous() or t.data_ptr() % 16
            for t in (state, staging)
        )
        or patterns < 0
        or patterns >> (3 * count)
    ):
        return False
    kind: catalog.ArtifactKind
    if pack:
        kind = "shard-sector-pack2" if width == 2 else "shard-sector-pack3"
    else:
        kind = "shard-sector-unpack2" if width == 2 else "shard-sector-unpack3"
    fn = function(state.device, kind, cache)
    if fn is None:
        return False
    _launch(
        fn,
        (state, staging),
        (
            n.bit_length() - 1 - width,
            patterns,
            *positions,
            *([0] if width == 2 else []),
        ),
        staging.numel() // 256,
        catalog.THREADS,
        shared_bytes=catalog._FACTOR_SHARED[kind],
    )
    return True
