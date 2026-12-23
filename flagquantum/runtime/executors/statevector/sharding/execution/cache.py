"""One immutable preparation per worker. Never cache a live distributed sweep."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from threading import local
from typing import TYPE_CHECKING

import torch

from flagquantum.compute.local.pytorch import (
    cuda_current_stream as cuda_current_stream,
)
from flagquantum.compute.local.pytorch import (
    cuda_stream_is_capturing as cuda_stream_is_capturing,
)
from flagquantum.core.runtime_config import get_runtime_config as get_runtime_config

from ...environment import DEFAULT_CUT_FULL_GRAPH, get_bool

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR

    from ...layout import PersistentStatevectorLayoutPlan
    from ...models import DistributedStatevectorPlan, StatevectorTraceReport
    from .layers import LayerCache


@dataclass(frozen=True)
class PreparedForward:
    ir: CircuitIR
    mapping: tuple[int, ...]
    layout: PersistentStatevectorLayoutPlan | None
    plan: DistributedStatevectorPlan
    validation: StatevectorTraceReport
    matrices: tuple[torch.Tensor, ...]
    layers: LayerCache


class _Recent(local):
    entry: tuple[tuple[object, ...], PreparedForward] | None = None


recent = _Recent()


def cached_ir(circuit_or_ir: object) -> CircuitIR | None:
    """Recover a validated immutable IR from the current preparation only."""
    if not get_bool("FQ_STATEVECTOR_CUT_FULL_GRAPH", DEFAULT_CUT_FULL_GRAPH):
        return None
    if recent.entry is None:
        return None
    snapshot = recent.entry[1].layers.cut_snapshot
    if snapshot is None:
        return None
    return snapshot.validated_structure(circuit_or_ir)


def static_program_key(ir: CircuitIR) -> tuple[object, ...] | None:
    """Key only literal gates. Mutable tensor values must be read on each run."""
    if ir.observables or ir.measurements or len(ir.instructions) > 4096:
        return None
    gates = []
    for item in ir.instructions:
        if item.metadata or item.matrix is not None or len(item.wires) > 2:
            return None
        params = []
        for name, value in item.params.items():
            if type(value) not in (float, int):
                return None
            params.append((name, repr(value)))
        gates.append((item.name, item.wires, tuple(params)))
    try:
        metadata = json.dumps(ir.metadata, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, OverflowError):
        return None
    return ir.n_wires, ir.shape, ir.dtype, ir.version, metadata, tuple(gates)


def preparation_key(
    ir: CircuitIR,
    device: torch.device,
    dtype: torch.dtype,
    world_size: int,
    local_world_size: int,
    persistent: bool,
    qubit_layout: str,
    *,
    checked_program: tuple[object, ...] | None = None,
) -> tuple[object, ...] | None:
    if (
        world_size <= 1
        or device.type != "cuda"
        or dtype not in (torch.complex64, torch.complex128)
        or qubit_layout != "canonical"
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or os.getenv("FQ_STATEVECTOR_PLAN_CACHE", "1").strip().lower()
        in {"0", "false", "off", "no"}
        or cuda_stream_is_capturing(device)
    ):
        return None
    program = checked_program if checked_program is not None else static_program_key(ir)
    if program is None:
        return None
    from ..communication.hierarchical import (
        configured_cross_dtype,
        configured_cross_scale,
        configured_dynamic_int8,
        configured_dynamic_int8_block_size,
    )

    configured = configured_cross_dtype(dtype)
    cross_dtype = str(configured).removeprefix("torch.")
    cross_scale = str(configured_cross_scale(configured))

    # Only stream-local reads of the matrices are allowed. Replay storage is private
    # to this stream and never doubles as a returned shard.
    return (
        program,
        dtype,
        world_size,
        local_world_size,
        persistent,
        get_runtime_config(),
        torch.is_inference_mode_enabled(),
        torch.get_default_dtype(),
        cuda_current_stream(device),
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", True),
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_PIPELINE", True),
        get_bool("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", False),
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", True),
        cross_dtype,
        cross_scale,
        configured_dynamic_int8(),
        str(configured_dynamic_int8_block_size()),
        os.getenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", "int8").strip().lower(),
    )
