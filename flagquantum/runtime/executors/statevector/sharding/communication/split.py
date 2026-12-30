"""Bind literal rotations to complete half-shard receive waves."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ctypes import c_void_p

    from ...forward_sweep import _ShardedForwardSweep
    from ...layout import StatevectorLayoutSwap
    from .joint import JointExchange


@dataclass(frozen=True)
class SplitReceive:
    function: c_void_p
    scalars: tuple[int, ...]


def _match(
    sweep: _ShardedForwardSweep, swaps: tuple[StatevectorLayoutSwap, ...]
) -> tuple[int, int, float, float] | None:
    i = swaps[0].before_instruction
    gates = sweep.ir.instructions[i : i + 3]
    if len(gates) != 3 or any(k in sweep.swaps_before for k in (i + 1, i + 2)):
        return None
    a, b, r = gates
    if (
        (a.name, b.name, r.name) != ("cry", "cz", "rx")
        or len(a.wires) != 2
        or a.wires != b.wires
        or r.wires != a.wires[1:]
    ):
        return None
    if any(g.metadata or g.matrix is not None for g in gates):
        return None
    if b.params or any(
        set(g.params) != {"theta"}
        or type(g.params["theta"]) not in (int, float)
        or abs(g.params["theta"]) > math.tau
        or not math.isfinite(g.params["theta"])
        for g in (a, r)
    ):
        return None
    control, target = a.wires
    if target not in {s.sharded_logical_qubit for s in swaps}:
        return None
    mapping = list(sweep.persistent_mapping)
    for swap in swaps:
        x, y = swap.local_logical_qubit, swap.sharded_logical_qubit
        mapping[x], mapping[y] = mapping[y], mapping[x]
    n = sweep.ir.n_wires - sweep.plan.rank_address_bits
    if max(mapping[control], mapping[target]) >= n or control == target:
        return None
    return (
        n - 1 - mapping[target],
        n - 1 - mapping[control],
        a.params["theta"],
        r.params["theta"],
    )


def _rotation(theta: float) -> tuple[int, int]:
    # The common shard ABI transports scalar values as 32-bit integers.
    half = float(struct.unpack("f", struct.pack("f", theta))[0]) / 2
    c, s = struct.unpack("ii", struct.pack("ff", math.cos(half), math.sin(half)))
    return int(c), int(s)


def bind_split(
    sweep: _ShardedForwardSweep, exchange: JointExchange
) -> SplitReceive | None:
    """Require all incoming sectors at once so no partial wave consumes gates."""
    width = len(exchange.swaps)
    count = (1 << width) - 1
    state = sweep.shard_state.amplitudes
    n = state.numel().bit_length() - 1
    if (
        width not in (2, 3)
        or exchange.parts != 2 * count
        or not state.is_cuda
        or state.dtype != torch.complex64
        or torch.is_grad_enabled()
        or not sweep.forward_only
        or not sweep.auto_layout
        or not width + 9 <= n <= 30
        or state.numel() != 1 << n
        or state.data_ptr() % 16
    ):
        return None
    spec = _match(sweep, exchange.swaps)
    if spec is None:
        return None
    target, ctrl, a, r = spec
    positions = exchange.position_bits
    if max(ctrl, target) >= n - 1 or min(ctrl, target) < 0 or target not in positions:
        return None
    for buffer in (sweep.layout_send_buffer, sweep.layout_receive_buffer):
        if (
            buffer is None
            or buffer.device != state.device
            or buffer.dtype != state.dtype
            or not buffer.is_contiguous()
            or buffer.data_ptr() % 16
            or buffer.numel() < (state.numel() >> (width + 1)) * count
        ):
            return None
    from flagquantum.simulation.statevector.triton.sharding import resolve_shard_kernel

    fn = resolve_shard_kernel(
        state.device,
        "shard-split2" if width == 2 else "shard-split3",
        sweep.shard_functions,
    )
    if fn is None:
        return None
    order = [(exchange.sector_patterns >> (3 * j)) & 7 for j in range(count)] + [
        exchange.retained_pattern
    ]
    inverse = sum(order.index(k) << (3 * k) for k in range(count + 1))
    return SplitReceive(
        fn,
        (
            inverse,
            *((*positions, 0)[:3]),
            positions.index(target),
            ctrl,
            *_rotation(a),
            *_rotation(r),
            n - width - 1,
        ),
    )
