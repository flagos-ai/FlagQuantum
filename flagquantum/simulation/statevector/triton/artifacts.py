"""Check matrix and product kernel availability before execution or graph replay."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...kernels.triton.statevector.runtime_tile_aot import (
    _active_context as active_context,
)
from ...kernels.triton.statevector.runtime_tile_aot import (
    indexed_product_aot_function,
    matrix_context,
    matrix_replay_allowed,
    runtime_tile_aot_function,
    small_matrix_aot_functions,
    wide_matrix_aot_functions,
)

if TYPE_CHECKING:
    import torch

__all__ = [
    "active_context",
    "has_dense_aot",
    "indexed_product_aot_function",
    "matrix_context",
    "matrix_replay_allowed",
    "small_matrix_aot_functions",
    "wide_matrix_aot_functions",
]


def has_dense_aot(target: torch.device, widths: set[int]) -> bool:
    return (
        2 not in widths or small_matrix_aot_functions(target, (2,)) is not None
    ) and (
        3 not in widths
        or runtime_tile_aot_function(target, 3, kind="dense") is not None
        or runtime_tile_aot_function(target, 3) is not None
    )
