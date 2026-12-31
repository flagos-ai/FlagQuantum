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
    projected: int = 0,
) -> None:
    """Compute the local part of a brickwork layer before blocking on its edge.

    Local splits only read the two input tensors. A stride of two keeps each
    pair disjoint from the boundary and every preceding pair. The main loop
    consumes split diagnostics in circuit order.
    """
    local = state.local_tensors
    left = min(instructions[index].wires)
    step = projected or (2 if left not in local else -2)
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
            # Across pending projections preserve the aligned exterior and
            # its bond dimensions. Ties produce a left identity.
            if projected and (
                (rows > cols) != (step > 0)
                or sweep.bonds[left + 1] != 2 * min(rows, cols)
            ):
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


def _advance_sweep_tail(
    state: RankOwnedMPSState,
    instructions: Sequence[Instruction],
    index: int,
    dimensions: list[int],
    rotations: dict[int, torch.Tensor],
    completed: dict[int, Mapping[str, Any]],
) -> None:
    """Run commuting exact gates while waiting for the other boundary owner.

    Leave every intervening projection and the first exact neighbor
    pending. Later same-axis rotations commute with that neighbor and
    preserve the exterior isometry seen by the projections.
    """
    start = min(instructions[index].wires)
    local = state.local_tensors
    step = -1 if start in local else 1
    cap = state.config.max_bond
    assert cap is not None
    pending = None
    for pos in range(index + 1, len(instructions)):
        gate = instructions[pos]
        left = start + step * (pos - index)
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
        rows, bond, cols = dimensions[left : left + 3]
        # A saturated projection leaves its bond unchanged, even when
        # the exterior dimension is smaller than a non-power-of-two cap.
        if pending is None and bond == cap and 2 * min(rows, cols) > cap:
            continue
        outer, inner = (cols, rows) if step > 0 else (rows, cols)
        if bond != 2 * outer or inner <= outer:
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
    """Schedule exact exterior pairs around a boundary or incoming gauge."""
    assert sweep is not None
    left = min(instructions[index].wires)
    owned = state.ownership[state.rank]
    start, end = owned[0], owned[-1]
    if left not in (start - 1, start, end - 1, end):
        return None
    dims = sweep.bonds
    if 2 * min(dims[left], dims[left + 2]) <= sweep.cap:
        return None
    if adjacent is not None:
        if left not in (start - 1, end) or index + 1 == len(instructions):
            return None
        nxt = left + (1 if left < start else -1)
        if instructions[index + 1].wires not in ((nxt, nxt + 1), (nxt + 1, nxt)):
            return None
        return partial(adjacent, state, instructions, index, dims, rotations, completed)
    # Boundary work runs after prepare. At a local cut the exterior must
    # already be aligned before we wait for the neighboring gauge.
    if left == start - 1 or (
        left == start and sweep.first < left and sweep.last <= left + 1
    ):
        stride = 2
    elif left == end or (
        left == end - 1 and sweep.last > left + 1 and sweep.first >= left
    ):
        stride = -2
    else:
        return None
    nxt = left + stride
    if index + 1 == len(instructions) or instructions[index + 1].wires not in (
        (nxt, nxt + 1),
        (nxt + 1, nxt),
    ):
        return None
    work = partial(
        _advance_disjoint_layer,
        state,
        instructions,
        index,
        completed,
        sweep,
        products,
        rotations,
        projected=stride,
    )
    if left in (start - 1, end):
        return work
    work()
    return None
