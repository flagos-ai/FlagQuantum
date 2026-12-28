"""Deterministic two-rank placement for an initially zero state."""

from __future__ import annotations

from dataclasses import replace

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.operators.schema import CONTROL_PARTNERS, get_operator_schema
from flagquantum.simulation.statevector.adjoint import _is_diagonal_instruction

from ...environment import get_bool
from ...layout import (
    PersistentStatevectorLayoutPlan,
    plan_persistent_statevector_layout,
    schedule_statevector_dependency_dag,
)
from ...program_cache import remap_instruction_qubits
from .cost import ShardCost

_CONTROLLED_GATES = frozenset(CONTROL_PARTNERS.values())


def is_controlled_pair(gate: Instruction) -> bool:
    """Only a built-in controlled pair guarantees two independent target blocks."""
    return (
        len(gate.wires) == 2 and gate.matrix is None and gate.name in _CONTROLLED_GATES
    )


def literal_forward_program(ir: CircuitIR) -> bool:
    """Only scalar gates can opt into the automatic inference sweep."""
    return (
        not ir.observables
        and not ir.measurements
        and 0 < len(ir.instructions) <= 4096
        and all(
            gate.matrix is None
            and not gate.metadata
            and len(gate.wires) <= 2
            and all(type(value) in (int, float) for value in gate.params.values())
            for gate in ir.instructions
        )
    )


def literal_control_pair(gate: Instruction) -> bool:
    """Prove the inactive block is identity without inspecting device tensors."""
    return (
        is_controlled_pair(gate)
        and not gate.metadata
        and all(
            type(value) in (int, float) and abs(value) <= 3.4e38
            for value in gate.params.values()
        )
    )


def is_matrix_gate(gate: Instruction, *, capacity: int = 2) -> bool:
    """A gate must fit the local shard or the smaller two-qubit factor kernel."""
    if gate.metadata or gate.matrix is not None or len(gate.wires) > capacity:
        return False
    schema = get_operator_schema(gate.name)
    return schema is not None and schema.unitary and schema.arity == len(gate.wires)


def _place(ir: CircuitIR, rank_qubit: int) -> tuple[CircuitIR, tuple[int, ...]]:
    mapping = list(range(ir.n_wires))
    mapping[rank_qubit], mapping[-1] = mapping[-1], mapping[rank_qubit]
    return apply_order(ir, tuple(mapping))


def _local_phase_program(ir: CircuitIR) -> bool:
    """A full product layer followed only by scalar diagonal gates."""
    n = ir.n_wires
    gates = ir.instructions
    if (
        not n + 4 <= len(gates) <= 4096
        or ir.measurements
        or ir.observables
        or not _is_diagonal_instruction(gates[-1])
    ):
        return False
    seen: set[int] = set()
    for i, gate in enumerate(gates):
        if (
            gate.matrix is not None
            or gate.metadata
            or not all(type(v) in (int, float) for v in gate.params.values())
        ):
            return False
        if i < n:
            if len(gate.wires) != 1 or gate.wires[0] in seen:
                return False
            seen.add(gate.wires[0])
        elif not 1 <= len(gate.wires) <= 2 or not _is_diagonal_instruction(gate):
            return False
    return True


def select_product_order(
    ir: CircuitIR, dtype: torch.dtype, world_size: int, local_world_size: int
) -> tuple[int, ...] | None:
    """Keep local tiles when rank control passes cost more than a local swap."""
    from ...forward import _cross_shard_cx_packing_enabled
    from ...local_gate_dispatch import _triton_local_1q_requested

    bits = world_size.bit_length() - 1
    local_bits = ir.n_wires - bits
    return product_rank_order(
        ir,
        bits,
        repeated_controls=(
            world_size == 2 * local_world_size
            and dtype == torch.complex64
            and _cross_shard_cx_packing_enabled()
            and _triton_local_1q_requested((1, 1 << local_bits), sharded_forward=True)
        ),
        idle_only=(
            dtype == torch.complex64
            and world_size == local_world_size
            and local_bits >= 26
        ),
    )


def product_rank_order(
    ir: CircuitIR,
    bits: int,
    *,
    idle_only: bool = False,
    allow_repeats: bool = True,
    repeated_controls: bool = False,
) -> tuple[int, ...] | None:
    """Reserve rank bits whose value is fixed after a complete product layer."""
    n = ir.n_wires
    if (
        not 0 < bits < n
        or not n < len(ir.instructions) <= 4096
        or ir.measurements
        or ir.observables
    ):
        return None
    available: set[int] = set()
    preparing = True
    repeated = False
    activity = [0] * n
    for gate in ir.instructions:
        wires = gate.wires
        if not is_matrix_gate(gate) or not all(
            type(v) in (float, int) for v in gate.params.values()
        ):
            return None
        if preparing and len(wires) == 1:
            repeated |= wires[0] in available
            if repeated and not allow_repeats:
                return None
            available.add(wires[0])
            # Static execution composes the entire single-qubit prefix.
            # Preserve the original boundary for a simple one-gate layer.
            preparing = repeated or len(available) < n
            continue
        if preparing and len(available) != n:
            return None
        preparing = False
        for w in wires:
            activity[w] += 1
        if not _is_diagonal_instruction(gate):
            available.difference_update(
                wires[1:] if is_controlled_pair(gate) else wires
            )
            if len(available) < bits:
                return None
    if preparing and len(available) != n:
        return None
    # Prefer idle qubits, then keep high-index rank qubits on equal activity.
    ranks = set(sorted(available, key=lambda w: (activity[w], -w))[:bits])
    if (idle_only or (repeated and not repeated_controls)) and any(
        activity[w] for w in ranks
    ):
        return None
    physical = sorted(range(n), key=lambda w: w in ranks)
    return tuple(physical.index(w) for w in range(n))


def apply_order(
    ir: CircuitIR, order: tuple[int, ...]
) -> tuple[CircuitIR, tuple[int, ...]]:
    """Remap operands while retaining the inverse interpretation of the result."""
    return (
        replace(
            ir,
            instructions=tuple(
                remap_instruction_qubits(i, order) for i in ir.instructions
            ),
            metadata={**ir.metadata, "statevector_logical_to_physical_wires": order},
        ),
        order,
    )


def plan_product_suffix(
    ir: CircuitIR,
    baseline: PersistentStatevectorLayoutPlan | None,
    world_size: int,
    local_world_size: int,
) -> tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan] | None:
    """Keep the host bit stationary while permitting swaps inside each host."""
    n = ir.n_wires
    host = n - (world_size.bit_length() - 1)
    if (
        world_size != 2 * local_world_size
        or baseline is None
        or not any(s.sharded_physical_qubit == host for s in baseline.swaps)
        or product_rank_order(ir, 1, allow_repeats=False) is None
    ):
        return None

    suffix, order, plan = select_forward_layout(
        replace(ir, instructions=ir.instructions[n:]),
        merge=True,
        world_size=world_size,
        local_world_size=local_world_size,
    )
    if (
        plan is None
        or not plan.swaps
        or len(plan.swaps) >= len(baseline.swaps)
        or any(s.sharded_physical_qubit == host for s in plan.swaps)
    ):
        return None
    # Product preparation uses the suffix's initial permutation. Restore
    # instruction offsets so no swap can cut through the product layer.
    prefix = tuple(remap_instruction_qubits(g, order) for g in ir.instructions[:n])
    swaps = tuple(
        replace(s, before_instruction=n + s.before_instruction) for s in plan.swaps
    )
    segments = tuple(
        replace(
            s,
            start_instruction=n + s.start_instruction,
            stop_instruction=n + s.stop_instruction,
        )
        for s in plan.segments
    )
    from ...layout import StatevectorLayoutSegment

    initial = StatevectorLayoutSegment(0, n, plan.initial_logical_to_physical)
    return (
        replace(suffix, instructions=prefix + suffix.instructions),
        order,
        replace(
            plan,
            swaps=swaps,
            segments=(initial, *segments),
            baseline_communication_gate_count=plan.baseline_communication_gate_count
            + plan.rank_bits,
        ),
    )


def select_forward_layout(
    ir: CircuitIR,
    *,
    merge: bool,
    world_size: int = 2,
    local_world_size: int | None = None,
) -> tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan | None]:
    """Compare estimated execution costs subject to a traffic reduction. Keep canonical order on ties."""
    if world_size != 2:
        from .multirank import multi_layout

        return multi_layout(
            ir,
            world_size,
            merge=merge,
            local_world_size=local_world_size,
        )
    identity = tuple(range(ir.n_wires))
    baseline = (ir, identity, None)
    if ir.measurements or ir.observables or len(ir.instructions) > 4096:
        return baseline
    activity = [0] * ir.n_wires
    cost = 0
    previous: tuple[int, ...] = ()
    region_cost = 0
    for gate in ir.instructions:
        if not is_matrix_gate(gate, capacity=ir.n_wires - 1):
            return baseline
        for wire in gate.wires:
            activity[wire] += 1
        if gate.wires != previous:
            previous = gate.wires
            region_cost = 0
        if ir.n_wires - 1 not in gate.wires or _is_diagonal_instruction(gate):
            continue
        controlled = is_controlled_pair(gate)
        if controlled and gate.wires[0] == ir.n_wires - 1:
            continue
        # A later mixing gate can widen a packed half-shard to a full exchange.
        required = 1 if controlled else 2
        if required > region_cost:
            cost += required - region_cost
            region_cost = required
    if not cost:
        return baseline
    cold = min(range(ir.n_wires), key=lambda w: (activity[w], -w))
    if not activity[cold]:
        placed, order = _place(ir, cold)
        return placed, order, None

    model = (
        ShardCost(ir.n_wires - 1, state_dtype=getattr(torch, ir.dtype))
        if get_bool("FQ_STATEVECTOR_SHARD_COST", True)
        else None
    )
    baseline_cost = cost
    baseline_score = model.layout(ir, cost) if model else float(cost)
    score = baseline_score
    # One residency interval combines every dependent gate before the next
    # eviction. Try a second initial placement only if it could save a swap.
    best: tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan | None] = (
        baseline
    )
    for wire in (ir.n_wires - 1, cold):
        if wire != ir.n_wires - 1:
            if not merge or cost <= 1:
                break
            placed, order = _place(ir, wire)
        else:
            placed, order = ir, identity
        scheduled = schedule_statevector_dependency_dag(placed, world_size=2)
        plan = plan_persistent_statevector_layout(scheduled, world_size=2)
        swaps = plan.layout_swap_count
        candidate = model.layout(scheduled, swaps, plan) if model else float(swaps)
        # A local-pass estimate is too coarse to justify extra traffic
        # over an already accepted placement.
        if (
            swaps < baseline_cost
            and candidate < baseline_score
            and (swaps < cost or (swaps == cost and candidate < score))
        ):
            score = candidate
            best = scheduled, order, plan
            cost = plan.layout_swap_count
        if cold == ir.n_wires - 1:
            break
    scheduled, order, layout = best
    if merge and model and layout and ir.n_wires >= 3 and len(layout.swaps) > 1:
        from .residency import _paired, partition

        proposal = partition(ir, len(layout.swaps))
        # Reorder commuting controls only if saving a streaming pass
        # can cover an extra launch on a system without the fused cubin.
        if proposal is None and 2 * model.shard_bytes / model.memory > model.launch:
            proposal = _paired(ir, len(layout.swaps))
        if proposal is not None:
            alt, placement, candidate_plan = proposal
            if (
                len(candidate_plan.swaps) == len(layout.swaps)
                or model.layout(alt, len(candidate_plan.swaps), candidate_plan) < score
            ):
                scheduled, layout = alt, candidate_plan
                order = placement
    if (
        layout is not None
        and get_bool("FQ_STATEVECTOR_PLAN_FUSION", True)
        and get_bool("FQ_STATEVECTOR_SHARD_PARTITION", True)
        and get_bool("FQ_STATEVECTOR_SHARD_TILES", True)
    ):
        from .schedule import rebalance

        scheduled, layout = rebalance(scheduled, layout)
    if (
        layout
        and layout.swaps
        and any(len(g.wires) == 2 for g in ir.instructions)
        and merge
    ):
        from .residency import contiguous

        return contiguous(scheduled, order, layout)
    return scheduled, order, layout
