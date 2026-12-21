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
)
from ...kernels.triton.statevector.sharding.batch import Batch, recording

if TYPE_CHECKING:
    import ctypes
    from types import ModuleType

    import torch

    from ...kernels.triton.statevector.aot.catalog import ArtifactKind

__all__ = [
    "Batch",
    "codec_runtime",
    "Functions",
    "resolve_shard_kernel",
    "involution",
    "missing_variants",
    "move_joint_sectors",
    "receive_cx",
    "receive_joint",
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
    return shard_aot.function(device, kind, cache)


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
