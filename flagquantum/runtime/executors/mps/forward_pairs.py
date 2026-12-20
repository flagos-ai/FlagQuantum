"""Bounded lookahead for independent rank-owned two-site gates."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from flagquantum.core.ir.circuit import Instruction

from ....simulation.mps.rank_local import apply_rank_local_mps_instruction
from .compiled_layers import _PreparedMPSOutput, collect_compiled_mps_layer
from .state import RankOwnedMPSState


def independent_pair_work(
    instructions: Sequence[Instruction],
    index: int,
    state: RankOwnedMPSState,
    cache: dict[int, _PreparedMPSOutput],
    balanced: bool,
) -> Callable[[], None] | None:
    """Prepare at most one independent local pair for an eager forward step."""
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
