"""Deterministic cost of simultaneous pairwise rank exchanges."""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR

    from ...layout import PersistentStatevectorLayoutPlan, StatevectorLayoutSwap

    Candidate = tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan]

from ...environment import get_bool
from ..planning.cost import ShardCost
from ..planning.residency import contiguous


def link_times(model: ShardCost, bits: int) -> tuple[float, ...]:
    """One half-shard send per XOR dimension, least significant bit first."""
    raw = os.getenv("FQ_STATEVECTOR_RANK_COSTS")
    if raw is None:
        return (model.launch + model.shard_bytes / (2 * model.link),) * bits
    try:
        rows = json.loads(raw)
        if isinstance(rows, list) and len(rows) == bits:
            times = []
            for row in rows:
                if (
                    not isinstance(row, list)
                    or len(row) != 2
                    or not all(
                        type(x) in (int, float) and math.isfinite(x) for x in row
                    )
                ):
                    break
                delay, bandwidth = row
                if delay < 0 or bandwidth <= 0:
                    break
                cost = delay + model.shard_bytes * 0.0005 / bandwidth
                if not math.isfinite(cost):
                    break
                times.append(cost)
            if len(times) == bits:
                return tuple(times)
    except (ValueError, OverflowError):
        pass
    raise ValueError(
        f"FQ_STATEVECTOR_RANK_COSTS requires {bits} [latency_us, GB_per_s] pairs"
    )


def joint_mode() -> bool | None:
    """None selects the deterministic automatic policy on all workers."""
    if os.getenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "auto").strip().lower() == "auto":
        return None
    return get_bool("FQ_STATEVECTOR_JOINT_EXCHANGE", False)


def joint_cost(
    model: ShardCost, bits: int, axes: tuple[int, ...], *, direct: bool
) -> float | None:
    """Return the selected joint cost in microseconds or None for serial.

    Bound the cost of each destination by the slowest participating XOR
    link at sector size. This deliberately discounts routes through a
    weak link. Strided sectors make an additional pass through send storage.
    """
    width = len(axes)
    mode = joint_mode()
    if (
        mode is False
        or not 2 <= width <= bits
        or len(set(axes)) != width
        or (mode is None and model.local_bits < 25)
    ):
        return None
    sectors = 1 << width
    small = link_times(
        ShardCost(model.local_bits - width + 1, model.memory, model.link, model.launch),
        bits,
    )
    memory = model.shard_bytes / model.memory
    joint = (sectors - 1) * max(small[i] for i in axes)
    joint += 2 * (1 - 1 / sectors) * memory * (1 if direct else 2)
    if mode is True:
        return joint
    links = link_times(model, bits)
    serial = sum(links[i] for i in axes) + 2 * width * memory
    return joint if joint + model.launch < serial else None


def joint_boundary(
    model: ShardCost, bits: int, swaps: Sequence[StatevectorLayoutSwap]
) -> float | None:
    wires = {x.local_physical_qubit for x in swaps}
    if len(wires) != len(swaps):
        return None
    axes = tuple(model.local_bits + bits - 1 - x.sharded_physical_qubit for x in swaps)
    return joint_cost(model, bits, axes, direct=wires == set(range(len(wires))))


def place(
    candidate: Candidate, model: ShardCost, links: tuple[float, ...]
) -> tuple[float, Candidate]:
    """Assign the busiest address slots to the cheapest links, then price cuts."""
    ir, order, plan = candidate
    n = ir.n_wires
    swaps = plan.swaps
    if swaps:
        counts = Counter(s.sharded_physical_qubit for s in swaps)
        slots = range(model.local_bits, n)
        # For additive per-swap costs the rearrangement inequality gives
        # the optimum over all permutations. Preserve slot order on ties.
        busy = sorted(slots, key=lambda w: -counts[w])
        cheap = sorted(slots, key=lambda w: links[n - 1 - w])
        assign = dict(zip(busy, cheap, strict=True))
        if len(set(links)) == 1:
            assign = {w: w for w in slots}
        ir, order, plan = contiguous(
            ir, order, plan, rank_order=tuple(assign[w] for w in slots)
        )
    from ..planning.partition import interval_cost

    cost = 0.0
    for segment in plan.segments:
        mapping = segment.logical_to_physical
        gates = ir.instructions[segment.start_instruction : segment.stop_instruction]
        word = tuple(
            tuple(model.local_bits - 1 - mapping[q] for q in gate.wires)
            for gate in gates
        )
        cost += interval_cost(model, word, tuple(g.name for g in gates))
    from itertools import groupby

    for _, group in groupby(plan.swaps, key=lambda x: x.before_instruction):
        boundary = tuple(group)
        joint = (
            joint_boundary(model, len(links), boundary) if len(boundary) > 1 else None
        )
        if joint is not None:
            cost += joint
            continue
        for swap in boundary:
            cost += links[n - 1 - swap.sharded_physical_qubit]
            packed = swap.local_physical_qubit != 0 or len(boundary) > 1
            cost += (1 + int(packed)) * model.shard_bytes / model.memory
    return cost, (ir, order, plan)
