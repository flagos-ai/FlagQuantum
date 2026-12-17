"""Verified, context-local launches of optional shard cubins."""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from typing import TYPE_CHECKING

from . import runtime_tile_aot as aot
from .shard_batch import recording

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
    kind: aot.ArtifactKind,
) -> ctypes.c_void_p | None:
    binary = aot._source_binary(directory, kind, arch)
    if binary is None:
        return None
    functions = aot._load_on_device(device, ((binary, aot._ARTIFACTS[kind][1]),))
    return functions[0] if functions else None


def function(
    device: torch.device, kind: aot.ArtifactKind, cache: Functions | None = None
) -> ctypes.c_void_p | None:
    if cache is None:
        return _resolve(device, kind)
    if kind not in cache:
        cache[kind] = _resolve(device, kind)
    return cache[kind]


def _resolve(device: torch.device, kind: aot.ArtifactKind) -> ctypes.c_void_p | None:
    if device.type != "cuda" or not _enabled():
        return None
    directory = aot._artifact_directory(os.getenv("FQ_TRITON_AOT_DIRECTORY"))
    arch = aot._device_arch(device)
    if (
        arch is None
        or not aot._artifact_present(directory, aot._artifact_name(kind, arch))
        or aot._jit_requested()
        or not (aot._can_skip_triton_import() or aot._triton_allows_aot())
    ):
        return None
    context = aot.matrix_context(device)
    return (
        None if context is None else _function(directory, device, arch, context, kind)
    )


def launch(
    kind: aot.ArtifactKind,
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
        counts = aot.SHARD_ABI[kind][-2:]
    if counts != (len(tensors), len(scalars)):
        raise ValueError("shard kernel argument count does not match ABI")
    if batch is not None:
        batch.append(fn, kind, tensors, scalars, grid)
    aot._launch(
        fn, tensors, scalars, grid, aot.THREADS, shared_bytes=aot._FACTOR_SHARED[kind]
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
        aot.pack_factor_bits(bits),
        state.numel() // 1024,
        cache,
    )


def missing_variants(device: torch.device) -> frozenset[int]:
    """Report absent manifests for scoring. Launch verifies the binary independently."""
    arch = aot._device_arch(device)
    if arch is None or aot._jit_requested() or not _enabled():
        return frozenset(range(1, 10))
    directory = aot._artifact_directory(os.getenv("FQ_TRITON_AOT_DIRECTORY"))
    kinds = ("shard-single", *(f"shard-tile{w}" for w in range(2, 9)), "factor-bridge")
    return frozenset(
        i
        for i, k in enumerate(kinds, 1)
        if not aot._artifact_present(directory, aot._artifact_name(k, arch))
    )
