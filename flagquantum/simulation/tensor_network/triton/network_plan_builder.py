"""Extract connected four-gate plans from two consecutive fused-pair plans."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .plan_builder import FusedPairPlan

_A800_FP64_TILE_BY_RANK = {
    4: 8,
    6: 8,
    7: 4,
    8: 2,
}


@dataclass(frozen=True)
class NetworkGatePlan:
    """One 4x4 gate expressed over four active binary state wires."""

    input_slots: tuple[int, int]
    gate_c: tuple[tuple[int, int], ...]
    gate_n: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class FusedNetworkPlan:
    """Apply four ordered 4x4 gates to one connected component in one launch."""

    gates: tuple[
        NetworkGatePlan,
        NetworkGatePlan,
        NetworkGatePlan,
        NetworkGatePlan,
    ]
    rank: int
    input_state: tuple[tuple[int, int], ...]
    output_state: tuple[tuple[int, int], ...]
    input_outer: tuple[tuple[int, int], ...]
    output_outer: tuple[tuple[int, int], ...]
    patches: int


def fused_network_launch_configuration(
    plan: FusedNetworkPlan,
    dtype: torch.dtype | None,
) -> tuple[int, int] | None:
    """Return measured A800 FP64 launch geometry when the plan is supported."""
    if dtype != torch.complex128:
        return None
    tile = _A800_FP64_TILE_BY_RANK.get(plan.rank)
    if tile is None:
        return None
    return tile, 1


def _coordinate_stride(
    mapping: tuple[tuple[int, int], ...],
    coordinate: int,
) -> int:
    values = [stride for bit, stride in mapping if bit == coordinate]
    if len(values) != 1:
        raise ValueError(f"expected one stride for coordinate bit {coordinate}")
    return values[0]


def _stride_coordinate(
    mapping: tuple[tuple[int, int], ...],
    stride: int,
) -> int:
    values = [bit for bit, value in mapping if value == stride]
    if len(values) != 1:
        raise ValueError(f"expected one coordinate bit for stride {stride}")
    return values[0]


def build_fused_network_plan(
    producer: FusedPairPlan,
    consumer: FusedPairPlan,
    *,
    state_bits: int,
) -> FusedNetworkPlan:
    """Connect two ordered fused pairs without changing their gate FMA order.

    The producer contributes its two atomic gates.  The consumer's two gates
    may read either producer outputs or producer pass-through axes.  All four
    are expressed over one active-wire state whose slots are preserved through
    the complete four-gate sequence.
    """

    for plan in (producer, consumer):
        if (plan.c1, plan.c2, plan.n1, plan.n2) != (4, 4, 4, 4):
            raise ValueError("fused networks currently require four 4x4 gates")
    if state_bits < 4:
        raise ValueError("fused network state has fewer than four binary axes")

    p_in_a = producer.input_c1
    p_in_b = producer.input_c2
    p_io = producer.input_outer
    p_out_a = producer.output_n1
    p_out_b = producer.output_n2
    p_oo = producer.output_outer

    q_in_c = consumer.input_c1
    q_in_d = consumer.input_c2
    q_io = consumer.input_outer
    q_out_c = consumer.output_n1
    q_out_d = consumer.output_n2
    q_oo = consumer.output_outer

    # Input-wire identities use their physical input stride. Intermediate and
    # output wire identities remain distinct even when a stride is reused in a
    # different coordinate system.
    active: list[tuple[str, int]] = []
    initial_physical: list[int] = []

    for mapping in (p_in_a, p_in_b):
        for coordinate in (0, 1):
            stride = _coordinate_stride(mapping, coordinate)
            token = ("input", stride)
            if token in active:
                raise ValueError(f"duplicate producer input stride {stride}")
            active.append(token)
            initial_physical.append(stride)

    produced_mid_strides = {stride for _, stride in (*p_out_a, *p_out_b)}
    for mapping in (q_in_c, q_in_d):
        for coordinate in (0, 1):
            mid_stride = _coordinate_stride(mapping, coordinate)
            if mid_stride in produced_mid_strides:
                continue
            producer_outer_bit = _stride_coordinate(p_oo, mid_stride)
            physical_stride = _coordinate_stride(p_io, producer_outer_bit)
            token = ("input", physical_stride)
            if token not in active:
                active.append(token)
                initial_physical.append(physical_stride)

    rank = len(active)
    if not 4 <= rank <= state_bits:
        raise ValueError(f"unexpected four-gate component rank {rank}")
    if len(set(initial_physical)) != rank:
        raise ValueError("four-gate component inputs are not distinct")

    input_to_mid = {
        _coordinate_stride(p_io, coordinate): _coordinate_stride(p_oo, coordinate)
        for coordinate in range(len(p_io))
    }

    def replace_gate_inputs(
        mapping: tuple[tuple[int, int], ...],
        tag: str,
    ) -> tuple[int, int]:
        positions = []
        for coordinate in (0, 1):
            stride = _coordinate_stride(mapping, coordinate)
            token = (tag, stride)
            if token not in active:
                raise ValueError(f"inactive {tag} stride {stride}")
            positions.append(active.index(token))
        if positions[0] == positions[1]:
            raise ValueError("a gate cannot consume one slot twice")
        return positions[0], positions[1]

    def make_gate(
        input_mapping: tuple[tuple[int, int], ...],
        gate_c: tuple[tuple[int, int], ...],
        gate_n: tuple[tuple[int, int], ...],
        output_c: tuple[tuple[int, int], ...],
        suffix: str,
    ) -> NetworkGatePlan:
        slot_c, slot_d = replace_gate_inputs(input_mapping, "mid")
        active[slot_c] = (suffix, _coordinate_stride(output_c, 0))
        active[slot_d] = (suffix, _coordinate_stride(output_c, 1))
        return NetworkGatePlan(
            input_slots=(slot_c, slot_d),
            gate_c=gate_c,
            gate_n=gate_n,
        )

    gates: list[NetworkGatePlan] = []
    for input_mapping, gate_c, gate_n, output_c in (
        (p_in_a, producer.gate1_c1, producer.gate1_n1, p_out_a),
        (p_in_b, producer.gate2_c2, producer.gate2_n2, p_out_b),
    ):
        p0, p1 = replace_gate_inputs(input_mapping, "input")
        active[p0] = ("mid", _coordinate_stride(output_c, 0))
        active[p1] = ("mid", _coordinate_stride(output_c, 1))
        gates.append(
            NetworkGatePlan(
                input_slots=(p0, p1),
                gate_c=gate_c,
                gate_n=gate_n,
            )
        )

    for index, token in enumerate(active):
        if token[0] == "input":
            active[index] = ("mid", input_to_mid[token[1]])
    if len(set(active)) != rank:
        raise ValueError("producer outputs collide with pass-through axes")

    gates.append(
        make_gate(
            q_in_c,
            consumer.gate1_c1,
            consumer.gate1_n1,
            q_out_c,
            "out",
        )
    )
    gates.append(
        make_gate(
            q_in_d,
            consumer.gate2_c2,
            consumer.gate2_n2,
            q_out_d,
            "out",
        )
    )

    mid_to_out = {
        _coordinate_stride(q_io, coordinate): _coordinate_stride(q_oo, coordinate)
        for coordinate in range(len(q_io))
    }
    for index, token in enumerate(active):
        if token[0] == "mid":
            if token[1] not in mid_to_out:
                raise ValueError("four-gate component left a non-output wire")
            active[index] = ("out", mid_to_out[token[1]])
    if any(tag != "out" for tag, _ in active):
        raise ValueError("four-gate component left a non-output wire")

    initial_physical_set = set(initial_physical)
    input_outer: list[tuple[int, int]] = []
    output_outer: list[tuple[int, int]] = []
    for physical_stride in sorted(
        1 << bit
        for bit in range(state_bits)
        if (1 << bit) not in initial_physical_set
    ):
        producer_outer_bit = _stride_coordinate(p_io, physical_stride)
        mid_stride = _coordinate_stride(p_oo, producer_outer_bit)
        consumer_outer_bit = _stride_coordinate(q_io, mid_stride)
        final_stride = _coordinate_stride(q_oo, consumer_outer_bit)
        input_outer.append((len(input_outer), physical_stride))
        output_outer.append((len(output_outer), final_stride))

    if rank + len(input_outer) != state_bits:
        raise ValueError("active and outer inputs do not partition the state")

    expected_strides = {1 << bit for bit in range(state_bits)}
    output_strides = [
        *(stride for _, stride in active),
        *(stride for _, stride in output_outer),
    ]
    if len(output_strides) != state_bits or set(output_strides) != expected_strides:
        raise ValueError("active and outer outputs do not partition the state")

    return FusedNetworkPlan(
        gates=(gates[0], gates[1], gates[2], gates[3]),
        rank=rank,
        input_state=tuple(
            (slot, stride) for slot, stride in enumerate(initial_physical)
        ),
        output_state=tuple(
            (slot, stride) for slot, (_, stride) in enumerate(active)
        ),
        input_outer=tuple(input_outer),
        output_outer=tuple(output_outer),
        patches=1 << len(input_outer),
    )
