"""Prepared zero-state execution for fixed, literal rotation and CX layers."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from flagquantum.compute.local.pytorch import (
    cuda_current_stream,
    cuda_device,
    cuda_stream_is_capturing,
)

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR


def _eligible(ir: CircuitIR) -> bool:
    """The first rotation block and first CX block seed the full state."""
    if (
        not 24 <= ir.n_wires <= 29
        or ir.shape not in ((), (1, 1 << ir.n_wires), (1 << ir.n_wires,))
        or ir.metadata.get("batch_size", 1) != 1
        or ir.metadata.get("logical_state_shape") is not None
        or ir.measurements
        or ir.observables
        or not 2 <= len(ir.instructions) <= 320
        or ir.instructions[0].name == "cx"
    ):
        return False
    rotated: set[int] = set()
    has_cx = False
    for g in ir.instructions:
        if (
            g.metadata
            or g.matrix is not None
            or any(type(w) is not int or not 0 <= w < ir.n_wires for w in g.wires)
        ):
            return False
        if g.name == "cx":
            if g.params or len(set(g.wires)) != 2 or len(g.wires) != 2:
                return False
            rotated.clear()
            has_cx = True
        elif g.name in ("rx", "ry") and len(g.wires) == 1:
            theta = g.params.get("theta")
            if (
                g.wires[0] in rotated
                or len(g.params) != 1
                or type(theta) not in (float, int)
                or theta is None
                or not abs(theta) <= 1e6
                or not math.isfinite(theta)
            ):
                return False
            rotated.add(g.wires[0])
        else:
            return False
    return has_cx


def prepare_literal_statevector(
    ir: CircuitIR, *, device: torch.device, dtype: torch.dtype
) -> Callable[[], torch.Tensor] | None:
    """Snapshot literal angles for repeated inference on one CUDA stream.

    Returns None on unsupported IR. Each invocation starts at zero and returns
    a new flat state in canonical order. Rebuild after parameter changes.
    """
    if (
        device.type != "cuda"
        or dtype not in (torch.complex64, torch.complex128)
        or ir.dtype != str(dtype).removeprefix("torch.")
        or (
            dtype == torch.complex64
            and torch.get_float32_matmul_precision() != "highest"
        )
        or not _eligible(ir)
    ):
        return None
    from .literal_factors import prepare_factors

    with torch.no_grad(), cuda_device(device):
        if cuda_stream_is_capturing(device):
            return None
        owner = cuda_current_stream(device)
        compute = prepare_factors(ir, owner.device, dtype)
        if compute is None:
            from flagquantum.simulation.kernels.triton.statevector.literal import (
                prepare_layers,
            )

            compute = prepare_layers(ir, dtype)

    @torch.no_grad()
    def run() -> torch.Tensor:
        with cuda_device(owner.device):
            if cuda_current_stream(owner.device) != owner or cuda_stream_is_capturing(
                owner.device
            ):
                raise RuntimeError("Use the preparation stream outside graph capture")
            return compute()

    return run
