"""Guard the parsed options of a stream-local product preparation."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from . import cache

if TYPE_CHECKING:
    from ...forward_sweep import _ShardedForwardSweep

# Include every environment input to product.configure and preparation_key.
# Use live bytes, including missing entries. A change always takes the normal
# parsing path so invalid values and default handling retain their semantics.
_KEYS = tuple(
    ("FQ_STATEVECTOR_" + name).encode("ascii")
    for name in (
        "AUTO_LAYOUT",
        "PERSISTENT_WIRE_LAYOUT",
        "AUTO_CUT",
        "CHAIN_CUT",
        "WINDOW_CUT",
        "COMPLEX_CUT",
        "CUT_GRAPH",
        "CUT_FULL_GRAPH",
        "CUT_FAST_PREP",
        "CUT_VECTOR_WRITE",
        "CUT_FUSION",
        "PRODUCT_INIT",
        "PAIR_LAYERS",
        "INTER_NODE_KET_CHECKPOINTS",
        "PLAN_CACHE",
        "MERGE_EXCHANGES",
        "SHARD_COST",
        "PLAN_FUSION",
        "RANK_COSTS",
        "JOINT_EXCHANGE",
        "HIERARCHICAL_EXCHANGE",
        "HIERARCHICAL_PIPELINE",
        "DIRECT_4BIT_EXCHANGE",
        "HIERARCHICAL_CROSS_FIRST",
        "HIERARCHICAL_CROSS_DTYPE",
        "HIERARCHICAL_CROSS_SCALE",
        "HIERARCHICAL_DYNAMIC_INT8",
        "HIERARCHICAL_INT8_BLOCK_SIZE",
        "HIERARCHICAL_INTRA_DTYPE",
    )
)


def signature(sweep: _ShardedForwardSweep) -> tuple[object, ...] | None:
    if (
        sys.implementation.name != "cpython"
        or os.name != "posix"
        or type(os.environ) is not getattr(os, "_Environ", None)
        or sweep.process_group is not None
        or sweep.resolved_device.type != "cuda"
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or cache.cuda_stream_is_capturing(sweep.resolved_device)
    ):
        return None
    data: object = getattr(os.environ, "_data", None)
    shared: object = getattr(os.environb, "_data", None)
    if type(data) is not dict or data is not shared:
        return None
    return (
        sweep.resolved_device,
        sweep.dtype,
        sweep.world_size,
        sweep.local_world_size,
        sweep.rank,
        sweep.persistent_wire_layout,
        sweep.wire_layout,
        cache.get_runtime_config(),
        torch.is_inference_mode_enabled(),
        torch.get_default_dtype(),
        cache.cuda_current_stream(sweep.resolved_device),
        tuple(map(data.get, _KEYS)),
    )


@dataclass(frozen=True)
class ProductPolicy:
    context: tuple[object, ...]
    vector: bool
    fusion: bool
    pair: bool
    initialize: bool
