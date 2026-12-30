"""Bounded local work independent of pending MPS boundary projections."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import torch

from flagquantum.core.ir.circuit import Instruction

from ....simulation.mps.rank_local import apply_rank_local_mps_instruction
from .canonicalization import _TruncationSweep
from .state import RankOwnedMPSState


def _advance_disjoint_layer(
    state: RankOwnedMPSState,
    instructions: Sequence[Instruction],
    index: int,
    completed: dict[int, Mapping[str, Any]],
    sweep: _TruncationSweep | None,
    products: Mapping[int, int],
    rotations: dict[int, torch.Tensor],
    *,
    projected: bool = False,
) -> None:
    """Compute the local part of a brickwork layer before blocking on its edge.

    Local splits only read the two input tensors. A stride of two keeps each
    pair disjoint from the boundary and every preceding pair. The main loop
    consumes split diagnostics in circuit order.
    """
    local = state.local_tensors
    left = min(instructions[index].wires)
    step = 2 if projected or left not in local else -2
    for pos in range(index + 1, min(index + 129, len(instructions))):
        left += step
        gate = instructions[pos]
        if (
            left not in local
            or left + 1 not in local
            or gate.wires
            not in (
                (left, left + 1),
                (left + 1, left),
            )
        ):
            break
        identity = False
        if sweep is not None:
            # Only exact pairs can run before center alignment. Their outer
            # bonds do not change on a stride-two run. A right identity
            # depends on the unresolved interval unless square gauges are enabled.
            rows, cols = sweep.bonds[left], sweep.bonds[left + 2]
            if pos in products:
                break
            if 2 * min(rows, cols) > sweep.cap:
                if projected:
                    continue
                break
            # A disjoint unitary plus a right identity preserves the row
            # isometry seen by every skipped projection. Don't change its bond.
            if projected and (rows <= cols or sweep.bonds[left + 1] != 2 * cols):
                break
            identity = sweep.cap >= 64
            if identity and rows > cols and not sweep.square_gauges:
                break
        ref = local[left]
        pair, info = apply_rank_local_mps_instruction(
            gate,
            (ref, local[left + 1]),
            state.config,
            bsz=1,
            dtype=ref.dtype,
            device=ref.device,
            matrix=rotations.pop(pos, None),
            identity=identity,
        )
        assert info is not None
        local[left], local[left + 1] = pair
        completed[pos] = info


def _advance_right_tail(
    state: RankOwnedMPSState,
    instructions: Sequence[Instruction],
    index: int,
    dimensions: list[int],
    rotations: dict[int, torch.Tensor],
    completed: dict[int, Mapping[str, Any]],
) -> None:
    """Run commuting exact gates while the left owner projects the boundary.

    Leave every intervening projection and the first exact neighbor
    pending. Later same-axis rotations commute with that neighbor and
    preserve the right isometry seen by the projections.
    """
    start = max(instructions[index].wires)
    local = state.local_tensors
    cap = state.config.max_bond
    pending = None
    for pos in range(index + 1, len(instructions)):
        gate = instructions[pos]
        left = start + pos - index - 1
        if left + 1 not in local or gate.wires not in (
            (left, left + 1),
            (left + 1, left),
        ):
            break
        # In the saturated interior the next projection keeps the
        # existing bond size. Never consume its inputs ahead of time.
        if (
            pending is None
            and dimensions[left] == dimensions[left + 1] == dimensions[left + 2] == cap
        ):
            continue
        if (
            dimensions[left + 1] != 2 * dimensions[left + 2]
            or dimensions[left] <= dimensions[left + 2]
        ):
            break
        if pending is None:
            pending = gate.name
            continue
        if gate.name != pending:
            break
        ref = local[left]
        pair, info = apply_rank_local_mps_instruction(
            gate,
            (ref, local[left + 1]),
            state.config,
            bsz=1,
            dtype=ref.dtype,
            device=ref.device,
            matrix=rotations.pop(pos, None),
            identity=True,
        )
        assert info is not None
        local[left], local[left + 1] = pair
        completed[pos] = info


def _projected_layer_work(
    state: RankOwnedMPSState,
    instructions: Sequence[Instruction],
    index: int,
    completed: dict[int, Mapping[str, Any]],
    sweep: _TruncationSweep | None,
    products: Mapping[int, int],
    rotations: dict[int, torch.Tensor],
    *,
    adjacent: Callable[..., None] | None = None,
) -> Callable[[], None] | None:
    """Overlap an outgoing right site or an incoming left gauge with tail work."""
    assert sweep is not None
    left = min(instructions[index].wires)
    start = state.ownership[state.rank][0]
    if not start or left not in (start - 1, start):
        return None
    dims = sweep.bonds
    if 2 * min(dims[left], dims[left + 2]) <= sweep.cap:
        return None
    if adjacent is not None:
        if left == start:
            return None
        return partial(adjacent, state, instructions, index, dims, rotations, completed)
    work = partial(
        _advance_disjoint_layer,
        state,
        instructions,
        index,
        completed,
        sweep,
        products,
        rotations,
        projected=True,
    )
    if left == start:
        # The preceding rank still has to produce the incoming gauge. The
        # suffix must already be aligned, since prepare has not run yet.
        if sweep.first < left and sweep.last <= left + 1:
            work()
        return None
    # The boundary projection aligns the suffix before sending its input.
    return work
