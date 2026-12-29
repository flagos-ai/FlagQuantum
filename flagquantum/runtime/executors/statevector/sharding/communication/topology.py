"""Deterministic cost of simultaneous pairwise rank exchanges."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import groupby, permutations
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR

    from ...layout import PersistentStatevectorLayoutPlan, StatevectorLayoutSwap

    Candidate = tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan]

from ...environment import get_bool
from ..planning.cost import ShardCost
from ..planning.residency import contiguous, place_slots


def link_times(model: ShardCost, bits: int) -> tuple[float, ...]:
    """One half-shard send per XOR dimension, least significant bit first."""
    raw = os.getenv("FQ_STATEVECTOR_RANK_COSTS")
    if raw is None:
        transfer = model.shard_bytes / (2 * model.link)
        return tuple(
            model.launch
            + transfer
            * (model.cross_node_scale if bit in model.cross_node_rank_bits else 1.0)
            for bit in range(bits)
        )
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


def joint_pipeline(*, two_by_two: bool, dtype: torch.dtype) -> bool:
    """Keep each peer transfer intact on two hosts with two ranks each."""
    return get_bool(
        "FQ_STATEVECTOR_JOINT_PIPELINE",
        not (two_by_two and dtype == torch.complex64),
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
    link at sector size. A destination that flips a cross-node rank bit
    pays the cross-node link; an on-node destination retains its faster
    intra-node link. Only boundaries that actually cross nodes are
    repriced this way, preserving single-node joint behavior.
    """
    width = len(axes)
    mode = joint_mode()
    # On four and eight ranks, 32 MiB complex64 shards already benefit
    # from exchanging the changed sectors together on repeated calls.
    minimum_bits = 22 if bits in (2, 3) and model.state_dtype == torch.complex64 else 25
    if (
        mode is False
        or not 2 <= width <= bits
        or len(set(axes)) != width
        or (
            mode is None
            and model.local_bits < minimum_bits
            and not model.cross_node_rank_bits
        )
    ):
        return None
    sectors = 1 << width
    small = link_times(
        replace(model, local_bits=model.local_bits - width + 1),
        bits,
    )
    memory = model.shard_bytes / model.memory
    # Price each destination by the links its XOR mask actually flips. On
    # two-node layouts this charges the seven on-node peers at intra-node
    # cost and only the eight node-flipping peers at cross-node cost.
    cross_axes = tuple(axis for axis in axes if axis in model.cross_node_rank_bits)
    if not cross_axes:
        joint = (sectors - 1) * max(small[axis] for axis in axes)
    else:
        joint = 0.0
        for mask in range(1, sectors):
            active = tuple(
                small[axes[index]] for index in range(width) if mask & (1 << index)
            )
            joint += max(active)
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


@dataclass(frozen=True)
class BoundaryTransport:
    """The path and traffic one persistent boundary actually submits."""

    path: str
    sent_bytes: int
    intra_node_bytes: int
    inter_node_bytes: int
    messages: int
    cost: float


def boundary_transport(
    model: ShardCost,
    bits: int,
    swaps: Sequence[StatevectorLayoutSwap],
    *,
    links: tuple[float, ...] | None = None,
) -> BoundaryTransport:
    """Classify one boundary in the same priority order as the executor."""
    if links is None:
        links = link_times(model, bits)
    boundary = tuple(swaps)
    width = len(boundary)
    shard_bytes = model.shard_bytes
    elements = shard_bytes // model.state_dtype.itemsize
    wires = {x.local_physical_qubit for x in boundary}
    axes = tuple(
        model.local_bits + bits - 1 - x.sharded_physical_qubit for x in boundary
    )

    if (
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", True)
        and bits == 4
        and model.cross_node_rank_bits == {3}
        and model.local_bits >= 4
        and width == 4
        and len(wires) == width
        and set(axes) == {0, 1, 2, 3}
    ):
        direct4 = get_bool("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", False)
        if direct4:
            from ..communication.hierarchical import (
                configured_cross_dtype,
                configured_dynamic_int8,
                configured_dynamic_int8_block_size,
            )

            dynamic_int8 = False
            if configured_dynamic_int8() and model.state_dtype == torch.complex64:
                block_size = configured_dynamic_int8_block_size()
                dynamic_int8 = elements % (16 * block_size) == 0
            if dynamic_int8:
                num_blocks = elements // block_size
                sent_per_peer = shard_bytes // 64 + (4 * num_blocks) // 16
                sent = 15 * sent_per_peer
                inter = 8 * sent_per_peer
                intra_transfer = 7 * sent_per_peer
                launches = 2
                path = "hierarchical-direct4-int8"
            else:
                cross_dtype = configured_cross_dtype(model.state_dtype)
                bytes_per_complex = (
                    cross_dtype.itemsize
                    if cross_dtype.is_complex
                    else 2 * cross_dtype.itemsize
                )
                sent_per_peer = (elements // 16) * bytes_per_complex
                sent = 15 * sent_per_peer
                inter = 8 * sent_per_peer
                intra_transfer = 7 * sent_per_peer
                launches = 1
                path = "hierarchical-direct4"
        else:
            from ..communication.hierarchical import (
                configured_dynamic_int8,
                configured_dynamic_int8_block_size,
                configured_intra_dtype,
            )

            dynamic_int8 = False
            half_elements = elements // 2
            if (
                configured_dynamic_int8()
                and model.state_dtype == torch.complex64
                and get_bool("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", True)
            ):
                block_size = configured_dynamic_int8_block_size()
                dynamic_int8 = half_elements % (8 * block_size) == 0
            if dynamic_int8:
                scale_bytes = 4 * (half_elements // block_size)
                intra_dtype = configured_intra_dtype()
                if intra_dtype.itemsize == 1:
                    sent_per_intra = shard_bytes // 64 + scale_bytes // 8
                elif intra_dtype.is_complex:
                    sent_per_intra = shard_bytes // 16
                else:
                    sent_per_intra = shard_bytes // 32
                intra_transfer = 7 * sent_per_intra
                inter = shard_bytes // 8 + scale_bytes
                sent = intra_transfer + inter
                launches = 4 if intra_dtype.itemsize == 1 else 2
                path = "hierarchical-int8"
            else:
                from ..communication.hierarchical import configured_cross_dtype

                cross_dtype = configured_cross_dtype(model.state_dtype)
                bytes_per_complex = (
                    cross_dtype.itemsize
                    if cross_dtype.is_complex
                    else 2 * cross_dtype.itemsize
                )
                intra_transfer = 7 * shard_bytes // 8
                inter = half_elements * bytes_per_complex
                sent = intra_transfer + inter
                launches = 2
                path = "hierarchical"
        cost = (
            launches * model.launch
            + intra_transfer / model.link
            + inter * model.cross_node_scale / model.link
            + 2 * sent / model.memory
        )
        return BoundaryTransport(
            path,
            sent,
            sent - inter,
            inter,
            15 if direct4 else 8,
            cost,
        )

    if width > 1:
        joint = joint_boundary(model, bits, boundary)
        if joint is not None:
            cross_axes = sum(axis in model.cross_node_rank_bits for axis in axes)
            sent = shard_bytes - (shard_bytes >> width)
            inter = shard_bytes - (shard_bytes >> cross_axes) if cross_axes else 0
            direct = wires == set(range(width))
            split = (
                not direct
                and model.local_bits >= 24
                and joint_pipeline(
                    two_by_two=bits == 2
                    and model.cross_node_rank_bits == frozenset({1}),
                    dtype=model.state_dtype,
                )
                and min(wires) != 0
            )
            messages = ((1 << width) - 1) * (2 if split else 1)
            return BoundaryTransport(
                "joint",
                sent,
                sent - inter,
                inter,
                messages,
                joint,
            )

    sent = 0
    inter = 0
    messages = 0
    cost = 0.0
    packed = width > 1
    for swap, axis in zip(boundary, axes, strict=True):
        peer_bytes = shard_bytes // 2
        peer_inter = peer_bytes if axis in model.cross_node_rank_bits else 0
        sent += peer_bytes
        inter += peer_inter
        messages += 1
        cost += links[axis]
        cost += (
            (1 + int(packed or swap.local_physical_qubit != 0))
            * shard_bytes
            / model.memory
        )
    return BoundaryTransport(
        "serial",
        sent,
        sent - inter,
        inter,
        messages,
        cost,
    )


def _local_tile_cost(
    ir: CircuitIR,
    plan: PersistentStatevectorLayoutPlan,
    model: ShardCost,
    order: tuple[int, ...] | None = None,
) -> float:
    from ..planning.partition import free_gate_cost, interval_cost, local_gate_axes

    cost = 0.0
    for segment in plan.segments:
        mapping = segment.logical_to_physical
        if order is not None:
            mapping = tuple(mapping[w] for w in order)
        gates = ir.instructions[segment.start_instruction : segment.stop_instruction]
        word: list[tuple[int, ...]] = []
        names: list[str] = []
        for gate in gates:
            axes = local_gate_axes(gate, mapping, model.local_bits)
            if axes is None:
                if word:
                    cost += interval_cost(model, tuple(word), tuple(names))
                    word.clear()
                    names.clear()
                cost += free_gate_cost(model, gate, mapping)
                continue
            word.append(axes)
            names.append(gate.name)
        if word:
            cost += interval_cost(model, tuple(word), tuple(names))
    return cost


def place(
    candidate: Candidate, model: ShardCost, links: tuple[float, ...]
) -> tuple[tuple[int, float, int, int, int], Candidate]:
    """Choose the best rank-slot permutation and retain its topology ranking."""
    key, slots = rank_placement(candidate, model, links, logical=False)
    if not slots:
        return key, candidate
    return key, contiguous(*candidate, rank_order=slots)


def rank_placement(
    candidate: Candidate, model: ShardCost, links: tuple[float, ...], *, logical: bool
) -> tuple[tuple[int, float, int, int, int], tuple[int, ...]]:
    """Price scheduled gates in logical or already remapped qubit coordinates.

    Compose the qubit permutation with each segment's mapping for pricing.
    An empty slot tuple keeps the input placement.
    """
    ir, order, plan = candidate
    n = ir.n_wires
    slots = tuple(range(model.local_bits, n))

    project = projection_enabled(model, len(links))

    local_costs: dict[tuple[int, ...], float] = {}

    def evaluate(
        current_plan: PersistentStatevectorLayoutPlan, local_cost: float
    ) -> tuple[int, float, int, int, int]:
        inter = 0
        cross_boundaries = 0
        cross_messages = 0
        sent = 0
        transport_cost = 0.0
        groups = groupby(current_plan.swaps, key=lambda swap: swap.before_instruction)
        for index, (_, group) in enumerate(groups):
            swaps = tuple(group)
            # Rank-slot permutations can put an inexpensive initial change
            # on the inter-host bit and keep subsequent exchanges local.
            if project and index == 0:
                # Slot permutations preserve gate locality. The physical
                # swap order still determines projection and copy costs.
                cost = _projection_cost(ir, swaps, model, order if logical else None)
                if cost is not None:
                    transport_cost += cost
                    continue
            measured = boundary_transport(model, len(links), swaps, links=links)
            sent += measured.sent_bytes
            inter += measured.inter_node_bytes
            transport_cost += measured.cost
            if measured.inter_node_bytes:
                cross_boundaries += 1
                cross_messages += measured.messages
        return (
            inter,
            transport_cost + local_cost,
            cross_boundaries,
            sent,
            cross_messages,
        )

    orders = (slots,) if not plan.swaps else permutations(slots)
    best_key = None
    best_order = slots
    for rank_order in orders:
        if rank_order == slots:
            permutation = None
            current_order, current_plan = order, plan
        else:
            permutation, current_order, current_plan = place_slots(
                order, plan, rank_order=rank_order
            )

        # Rank labels affect transport, but only local axes affect tile costs.
        axes = tuple(min(bit, model.local_bits) for bit in current_order)
        if axes not in local_costs:
            local_costs[axes] = _local_tile_cost(
                ir, current_plan, model, current_order if logical else permutation
            )
        key = evaluate(current_plan, local_costs[axes])
        if best_key is None or key < best_key:
            best_key = key
            best_order = rank_order
    assert best_key is not None
    return best_key, () if best_order == slots else best_order


def _projection_cost(
    program: CircuitIR,
    swaps: tuple[StatevectorLayoutSwap, ...],
    model: ShardCost,
    order: tuple[int, ...] | None = None,
) -> float | None:
    from ..execution.prefix import projection_boundary, projection_gate

    stop = swaps[0].before_instruction
    entry = projection_boundary(
        program, stop, swaps, False, rank_width=program.n_wires - model.local_bits
    )
    if entry is None or not all(
        projection_gate(g, model.local_bits, order) for g in program.instructions[:stop]
    ):
        return None
    # Charge the busiest rank for slice copies and clearing.
    passes = 1 if entry[1].leading else len(swaps)
    return passes * (2 * model.launch + 1.5 * model.shard_bytes / model.memory)


def projection_enabled(model: ShardCost, bits: int) -> bool:
    from ...forward import _ket_checkpoint_mode

    return (
        bits in (2, 3)
        and model.cross_node_rank_bits == frozenset({bits - 1})
        and model.state_dtype == torch.complex64
        and "FQ_STATEVECTOR_RANK_COSTS" not in os.environ
        and _ket_checkpoint_mode() != "all"
    )
