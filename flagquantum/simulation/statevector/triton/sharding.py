"""Admission and recording of precompiled distributed statevector operations."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from ...kernels.triton.statevector import runtime_tile_aot as aot
from ...kernels.triton.statevector.aot import validation
from ...kernels.triton.statevector.cx_linear import involution
from ...kernels.triton.statevector.sharding import aot as shard_aot
from ...kernels.triton.statevector.sharding.aot import (
    Functions,
    missing_variants,
    move_joint_sectors,
    receive_cx,
    receive_joint,
    receive_slice,
    receive_split,
)
from ...kernels.triton.statevector.sharding.batch import Batch, recording

if TYPE_CHECKING:
    import ctypes
    from types import ModuleType

    import torch

    from ...kernels.triton.statevector.aot.catalog import ArtifactKind

__all__ = [
    "Batch",
    "launch_x_basis",
    "launch_shared_x_basis",
    "x_basis_available",
    "codec_runtime",
    "Functions",
    "resolve_shard_kernel",
    "prepare_shard_kernels",
    "involution",
    "missing_variants",
    "move_joint_sectors",
    "receive_cx",
    "receive_joint",
    "receive_split",
    "receive_slice",
    "recording",
    "replay_identity",
]


def codec_runtime() -> ModuleType:
    """Return the active shard AOT adapter for hierarchical codec dispatch."""
    return shard_aot


def resolve_shard_kernel(
    device: torch.device, kind: ArtifactKind, cache: Functions | None = None
) -> ctypes.c_void_p | None:
    """Resolve a shard artifact against the active provider and sweep cache."""
    if kind in ("shard-split2", "shard-split3") and aot._device_arch(device) != 80:
        return None
    return shard_aot.function(device, kind, cache)


def prepare_shard_kernels(device: torch.device, cache: Functions) -> None:
    """Resolve common SM80 kernels before queued exchanges can block module loads."""
    if aot._device_arch(device) != 80:
        return
    from ...kernels.triton.statevector.aot.catalog import _ARTIFACTS

    families = (
        "shard-tile",
        "shard-bridge",
        "shard-sector-",
        "shard-joint",
        "shard-split",
    )
    for kind in _ARTIFACTS:
        if kind in ("shard-single", "factor-bridge") or (
            kind.startswith(families) and not kind.endswith("-low")
        ):
            resolve_shard_kernel(device, kind, cache)


def replay_identity(device: torch.device) -> tuple[Path, int] | None:
    """Bind a shard replay to its artifact directory and active CUDA context."""
    if not shard_aot._enabled() or aot._jit_requested():
        return None
    arch = aot._device_arch(device)
    directory = validation._artifact_directory(os.getenv("FQ_TRITON_AOT_DIRECTORY"))
    if arch is None or not validation._artifact_present(
        directory, validation._artifact_name("shard-single", arch)
    ):
        return None
    if not (aot._can_skip_triton_import() or aot._triton_allows_aot()):
        return None
    context = aot.matrix_context(device)
    if context is None:
        return None
    return directory, context


def launch_x_basis(
    state: torch.Tensor,
    factors: tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ],
    rank: int,
    cache: Functions,
) -> bool:
    """Bind a whole-shard writer to the same replay as the basis change."""
    return shard_aot.launch(
        "shard-x-basis",
        (state, *factors),
        (factors[4].numel(), factors[2].numel().bit_length() - 1, rank),
        state.numel() // 256,
        cache,
    )


def launch_shared_x_basis(
    state: torch.Tensor,
    factors: tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ],
    rank: int,
    cache: Functions,
) -> bool:
    """Use the optional striped writer only for a supported rank."""
    if rank != 0 or resolve_shard_kernel(state.device, "shard-x-shared", cache) is None:
        return launch_x_basis(state, factors, rank, cache)
    return shard_aot.launch(
        "shard-x-shared",
        (state, *factors),
        (factors[4].numel(), factors[2].numel().bit_length() - 1, rank),
        state.numel() // 1024,
        cache,
    )


def x_basis_available(
    device: torch.device, groups: tuple[tuple[int, ...], ...], cache: Functions
) -> bool:
    """Resolve the writer and every basis-change tile before any writes."""
    from ...kernels.triton.statevector.aot.catalog import artifact_kind

    return resolve_shard_kernel(device, "shard-x-basis", cache) is not None and all(
        resolve_shard_kernel(device, artifact_kind(f"shard-tile{len(group)}"), cache)
        is not None
        for group in groups
    )
