"""Plan adjacent operations for an exact, fixed-ownership MPS forward."""

from __future__ import annotations

from collections.abc import Sequence

from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.mps.exact_routing import ExactRoute, _plan

from .state import validate_mps_ownership


def plan_exact_layout(
    gates: tuple[Instruction, ...],
    *,
    wires: int,
    max_bond: int,
    cutoff: float,
    ownership: Sequence[Sequence[int]],
    local_world_size: int,
) -> ExactRoute | None:
    """Prefer fewer node crossings, then fewer rank crossings, then fewer swaps.

    The caller starts at unit bonds and applies a zero-cutoff, no-grad
    forward with fixed contiguous shards. Every SWAP must be lowered
    literally. The result includes the final restoration to logical order.
    Return None to retain immediate restoration when no plan improves it.
    """
    parts = validate_mps_ownership(ownership, wires, len(ownership))
    if local_world_size < 1 or len(parts) % local_world_size:
        raise ValueError("Expected equal-sized nodes")
    if cutoff != 0 or max_bond < 1 or int(max_bond).bit_length() <= wires // 2:
        return None
    for gate in gates:
        if (
            len(gate.wires) not in (1, 2)
            or len(set(gate.wires)) != len(gate.wires)
            or any(q < 0 or q >= wires for q in gate.wires)
            or gate.metadata.get("is_channel")
        ):
            raise ValueError("Expected one- or two-site unitary instructions")
    owners = tuple(rank for rank, part in enumerate(parts) for _ in part)
    cuts = {i for i in range(wires - 1) if owners[i] != owners[i + 1]}
    nodes = {
        i
        for i in cuts
        if owners[i] // local_world_size != owners[i + 1] // local_world_size
    }

    def cost(bonds: list[int]) -> tuple[int, int, int]:
        return sum(i in nodes for i in bonds), sum(i in cuts for i in bonds), len(bonds)

    original = []
    for gate in gates:
        if len(gate.wires) == 2:
            left, right = sorted(gate.wires)
            original.extend(range(left, right))
            original.extend(range(left + 1, right))
    baseline = cost(original)
    if not baseline[1]:
        return None
    coordinates = tuple(
        i + wires * (r + len(parts) * (r // local_world_size))
        for i, r in enumerate(owners)
    )
    best = None
    best_cost = baseline
    for pivot, metric in (
        (None, coordinates),
        (None, None),
        (0, None),
        (1, None),
        (2, None),
    ):
        plan = _plan(gates, wires, 0, pivot, coordinates=metric)
        if plan.saved <= 0:
            continue
        bonds = list(plan.restore)
        for swaps, sites in plan.steps:
            bonds.extend(swaps)
            if len(sites) == 2:
                bonds.append(min(sites))
        score = cost(bonds)
        if score < best_cost and score[1] <= baseline[1]:
            best_cost, best = score, plan
    return best
