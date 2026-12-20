"""Bounded lookahead for independent rank-owned two-site gates."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from flagquantum.core.ir.circuit import Instruction

from ....simulation.mps.rank_local import (
    _apply_rank_bucket,
    apply_rank_local_mps_instruction,
)
from .compiled_layers import _PreparedMPSOutput, collect_compiled_mps_layer
from .state import RankOwnedMPSState


def prepare_local_buckets(
    instructions: Sequence[Instruction],
    index: int,
    state: RankOwnedMPSState,
    cache: dict[int, _PreparedMPSOutput],
) -> int:
    """Cache one disjoint layer, leaving boundary and reversed gates in order."""
    groups: dict[tuple[tuple[int, ...], ...], list[int]] = {}
    end = index
    for position, _, wires in collect_compiled_mps_layer(instructions, index):
        end = position
        if position in cache or len(wires) != len(instructions[index].wires):
            continue
        if wires != tuple(sorted(wires)) or not all(
            w in state.local_tensors for w in wires
        ):
            continue
        key = tuple(tuple(state.local_tensors[w].shape) for w in wires)
        groups.setdefault(key, []).append(position)
    for positions in groups.values():
        for start in range(0, len(positions), 32):
            chunk = positions[start : start + 32]
            if len(chunk) < 2:
                continue
            gates = [instructions[i] for i in chunk]
            sites = [
                tuple(state.local_tensors[w] for w in gate.wires) for gate in gates
            ]
            cache.update(
                zip(chunk, _apply_rank_bucket(gates, sites, state.config), strict=True)
            )
    return end


def independent_pair_work(
    instructions: Sequence[Instruction],
    index: int,
    state: RankOwnedMPSState,
    cache: dict[int, _PreparedMPSOutput],
    balanced: bool,
    *,
    buckets: bool = False,
) -> Callable[[], None] | None:
    """Prepare independent local work for an eager forward step."""
    if cache or max(instructions[index].wires) not in state.local_tensors:
        return None
    candidate = next(
        (
            item
            for item in collect_compiled_mps_layer(instructions, index)[1:]
            if len(item[2]) == 2 and all(q in state.local_tensors for q in item[2])
        ),
        None,
    )
    if candidate is None:
        return None
    position, gate, wires = candidate
    left = min(wires)
    pair = (state.local_tensors[left], state.local_tensors[left + 1])

    def prepare() -> None:
        if buckets:
            prepare_local_buckets(instructions, index, state, cache)
            if position in cache:
                return
        tensors, info = apply_rank_local_mps_instruction(
            gate,
            pair,
            state.config,
            bsz=state.bsz,
            device=pair[0].device,
            dtype=pair[0].dtype,
            balanced=balanced,
        )
        assert info is not None
        cache[position] = (tensors[0], tensors[1], info)

    return prepare
