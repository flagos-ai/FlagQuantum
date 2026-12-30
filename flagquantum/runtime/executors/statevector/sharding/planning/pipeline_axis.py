"""Choose the local half-shard axis without changing rank ownership."""

from __future__ import annotations

from dataclasses import replace
from itertools import groupby
from typing import TYPE_CHECKING

from ...environment import get_bool
from ...program_cache import remap_instruction_qubits

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR

    from ...forward_sweep import _ShardedForwardSweep
    from ...layout import PersistentStatevectorLayoutPlan


def _axis(ir: CircuitIR, plan: PersistentStatevectorLayoutPlan) -> int:
    """Prefer axes untouched by early work on the arriving half."""
    local = plan.n_qubits - plan.rank_bits
    segments = {s.start_instruction: s for s in plan.segments}
    cost = [0, 0, 0]
    remote = [0, 0, 0]
    for index, boundary in groupby(plan.swaps, key=lambda s: s.before_instruction):
        swaps = tuple(boundary)
        segment = segments.get(index)
        axes = {s.local_physical_qubit for s in swaps}
        if segment is None or len(axes) != len(swaps) or len(axes) not in (2, 3):
            return 0
        # A permutation of the first three slots preserves direct triples.
        # Reject any pair that could become direct or cease to be direct.
        if axes == {0, 1, 2}:
            continue
        if len(axes) == 2 and max(axes) < 3:
            return 0
        cross = any(s.sharded_physical_qubit == local for s in swaps)
        for axis in axes:
            if axis < 3:
                # The initial rank selection may be a local projection.
                if index != plan.swaps[0].before_instruction:
                    remote[axis] += int(cross)
                cost[axis] += 24
        # A half can run only until an operation touches the leading bit.
        # Look farther ahead for slower inter-host waves. Rank operands
        # end a local interval even if the persistent layout is unchanged.
        pending = {0, 1, 2}
        stop = min(segment.stop_instruction, index + (72 if cross else 24))
        for j in range(index, stop):
            positions = tuple(
                segment.logical_to_physical[q] for q in ir.instructions[j].wires
            )
            if any(q >= local for q in positions):
                break
            for q in positions:
                if q in pending:
                    cost[q] += (72 if cross else 24) - (j - index)
                    pending.remove(q)
            if not pending:
                break
    chosen = min(range(3), key=cost.__getitem__)
    # A split adds peer messages. Require two more remote boundaries
    # whose exchanged positions leave the leading axis free.
    if remote[0] - remote[chosen] < 2:
        return 0
    if local == 29:
        # Keep the compact fallback legal at every subsequent boundary.
        # Only the initial projection may occupy the split axis.
        first = plan.swaps[0].before_instruction
        if any(
            s.local_physical_qubit == chosen and s.before_instruction != first
            for s in plan.swaps
        ):
            return 0
    return chosen


def place_pipeline_axis(
    ir: CircuitIR,
    order: tuple[int, ...],
    plan: PersistentStatevectorLayoutPlan,
) -> tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan]:
    """Restrict changes to measured two-host shard geometries."""
    if (
        plan.rank_bits != 3
        or plan.n_qubits - plan.rank_bits not in (27, 29)
        or ir.dtype != "complex64"
        or not get_bool("FQ_STATEVECTOR_JOINT_PIPELINE", True)
        or not get_bool("FQ_STATEVECTOR_SECTOR_COPY", True)
        or not get_bool("FQ_STATEVECTOR_SHARD_COST", True)
    ):
        return ir, order, plan
    from ..communication.topology import joint_mode

    if joint_mode() is False:
        return ir, order, plan
    axis = _axis(ir, plan)
    if not axis:
        return ir, order, plan
    from .residency import _rename

    permutation = list(range(plan.n_qubits))
    permutation[0], permutation[axis] = axis, 0
    p, placed, mapped = _rename(order, plan, tuple(permutation))
    scheduled = replace(
        ir,
        instructions=tuple(remap_instruction_qubits(g, p) for g in ir.instructions),
        metadata={**ir.metadata, "statevector_logical_to_physical_wires": placed},
    )
    return scheduled, placed, mapped


def configure_pipeline_axis(sweep: _ShardedForwardSweep) -> None:
    """Apply split placement only after automatic layout and suffix selection."""
    if (
        sweep.forward_only
        and sweep.merge_layout
        and not sweep.product_prefix
        and sweep.resolved_device.type == "cuda"
        and (sweep.world_size, sweep.local_world_size) == (8, 4)
        and sweep.persistent_plan is not None
    ):
        sweep.ir, sweep.logical_to_physical, sweep.persistent_plan = (
            place_pipeline_axis(
                sweep.ir, sweep.logical_to_physical, sweep.persistent_plan
            )
        )


def place_deep_axis(
    ir: CircuitIR,
    order: tuple[int, ...],
    plan: PersistentStatevectorLayoutPlan,
) -> tuple[tuple[int, ...], PersistentStatevectorLayoutPlan]:
    """Expose independent local tiles during the second wave of long joint cuts."""
    from ..communication.topology import joint_mode
    from .partition import _admit
    from .residency import _rename

    if (
        ir.dtype != "complex64"
        or joint_mode() is False
        or not get_bool("FQ_STATEVECTOR_JOINT_PIPELINE", True)
        or not get_bool("FQ_STATEVECTOR_SECTOR_COPY", True)
        or not get_bool("FQ_STATEVECTOR_PLAN_FUSION", True)
    ):
        return order, plan

    local = plan.n_qubits - plan.rank_bits
    # Preserve the five low address bits for coalesced copies. A single
    # exchange must retain its axis. The first cut can be a local projection.
    scores = [0] * (local - 5)
    excluded = set()
    boundaries = set()
    for start, group in groupby(plan.swaps, key=lambda s: s.before_instruction):
        positions = {swap.local_physical_qubit for swap in group}
        if len(positions) != 3:
            excluded.update(positions)
        elif positions == {0, 1, 2} and start != plan.swaps[0].before_instruction:
            return order, plan
        else:
            boundaries.add(start)
    if 0 in excluded or len(boundaries) <= 8:
        return order, plan

    for segment in plan.segments[1:]:
        start = segment.start_instruction
        if start not in boundaries:
            continue
        gates = ir.instructions[start : min(start + 512, segment.stop_instruction)]
        mapping = segment.logical_to_physical
        axes = tuple(local - 1 - mapping[q] for q in order)
        word = tuple(tuple(axes[q] for q in g.wires) for g in gates)
        admitted = _admit(word, 8, tuple(g.name for g in gates))
        if admitted is None:
            continue
        factors, _, tiles = admitted
        # Count the prefix before each axis first participates. The second
        # transfer hides only a few half-shard passes, even for a long tail.
        available = set(range(len(scores)))
        for tile in tiles[:5]:
            for index in tile:
                for bit in factors[index]:
                    available.discard(local - 1 - bit)
            for axis in available:
                scores[axis] += 1

    axis = max(
        (i for i in range(len(scores)) if i not in excluded), key=scores.__getitem__
    )
    if scores[axis] < scores[0] + len(boundaries):
        return order, plan
    perm = list(range(plan.n_qubits))
    perm[0], perm[axis] = axis, 0
    _, placed, mapped = _rename(order, plan, tuple(perm))
    return placed, mapped
