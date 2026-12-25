"""Dependency-preserving instruction scheduling for rank-owned MPS execution."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from flagquantum.core.ir.circuit import Instruction

# These built-in operators are diagonal in the computational basis for every
# valid parameter value. Custom matrices take the exact elementwise proof path
# below, so a matrix-based operation is never classified by its spelling.
_DIAGONAL_OPCODES = frozenset(
    {
        "i",
        "id",
        "z",
        "s",
        "sd",
        "sdg",
        "t",
        "td",
        "tdg",
        "rz",
        "phase",
        "p",
        "u1",
        "cz",
        "crz",
        "cphase",
        "rzz",
    }
)


@dataclass(frozen=True)
class MPSForwardInstructionSchedule:
    """An auditable execution order over original circuit indices."""

    instruction_order: tuple[int, ...]
    wave_count: int
    reordered_instruction_count: int
    policy: str = "dependency_preserving_commuting_waves_v1"
    # Indexed by original instruction index.  The executor uses equal wave
    # identifiers to batch mutually commuting rank-local gates.  Empty means
    # the policy did not expose dependency waves (compiled or rebalance order).
    instruction_waves: tuple[int, ...] = ()

    @property
    def reordered(self) -> bool:
        return any(
            position != instruction
            for position, instruction in enumerate(self.instruction_order)
        )


def _matrix_diagonal_flags(
    instructions: Sequence[Instruction],
) -> list[bool | None]:
    """Prove exact computational-basis diagonality for carried matrices.

    Matrices are grouped by device and dtype so CUDA inputs are checked in one
    synchronous decision per group rather than one host transfer per gate.
    ``None`` means the gate carries no torch matrix and still needs opcode
    classification.
    """

    flags: list[bool | None] = [None] * len(instructions)
    groups: dict[
        tuple[torch.device, torch.dtype, int], list[tuple[int, torch.Tensor]]
    ] = defaultdict(list)
    for index, instruction in enumerate(instructions):
        matrix = instruction.matrix
        if matrix is None:
            continue
        if not isinstance(matrix, torch.Tensor):
            flags[index] = False
            continue
        arity = len(instruction.wires)
        dimension = 2**arity
        if (
            matrix.ndim < 2
            or tuple(matrix.shape[-2:]) != (dimension, dimension)
            or matrix.numel() == 0
        ):
            flags[index] = False
            continue
        groups[(matrix.device, matrix.dtype, arity)].append(
            (index, matrix.detach().reshape(-1, dimension, dimension))
        )

    for entries in groups.values():
        operators = torch.cat([matrix for _, matrix in entries], dim=0)
        diagonals = operators.diagonal(dim1=-2, dim2=-1)
        valid = operators == torch.diag_embed(diagonals)
        valid = valid.all(dim=(-2, -1)) & torch.isfinite(diagonals).all(dim=-1)
        rows = valid.tolist()
        cursor = 0
        for index, matrix in entries:
            width = int(matrix.shape[0])
            flags[index] = all(rows[cursor : cursor + width])
            cursor += width
    return flags


def _diagonal_flags(instructions: Sequence[Instruction]) -> list[bool]:
    carried = _matrix_diagonal_flags(instructions)
    return [
        (
            is_diagonal
            if is_diagonal is not None
            else instruction.matrix is None
            and instruction.name in _DIAGONAL_OPCODES
            and not instruction.metadata.get("is_channel")
        )
        for instruction, is_diagonal in zip(instructions, carried, strict=True)
    ]


def plan_mps_forward_schedule(
    instructions: Sequence[Instruction],
    *,
    ownership: Sequence[Sequence[int]] | None = None,
) -> MPSForwardInstructionSchedule:
    """Return a legal order that exposes commuting gates as parallel waves.

    Two operations are treated as commuting only when the sites they act on are
    disjoint, or when both operators are proven diagonal in the computational
    basis. Every other overlapping pair keeps its input order. A gate joins the
    first wave after all of its noncommuting predecessors.

    When rank ownership is supplied, one commuting wave is pipelined across
    ranks. Commuting two-site gates local to each rank stay contiguous and
    retain their input order, which preserves the monotonically growing bond
    dimensions of a neighbouring-bond sweep. Cross-rank boundary gates run
    afterwards in greedily selected disjoint rank pairs. With one rank owner
    the input order is preserved exactly.
    """

    if not instructions:
        return MPSForwardInstructionSchedule((), 0, 0, instruction_waves=())

    diagonal = _diagonal_flags(instructions)
    # Per-site maxima make the dependency wave computation linear in instruction
    # count and operation arity instead of quadratic in gate count.
    latest_any_wave: dict[int, int] = {}
    latest_nondiagonal_wave: dict[int, int] = {}
    waves: list[int] = []
    for index, instruction in enumerate(instructions):
        wires = tuple(int(wire) for wire in instruction.wires)
        if diagonal[index]:
            predecessors = (latest_nondiagonal_wave.get(wire, -1) for wire in wires)
        else:
            predecessors = (latest_any_wave.get(wire, -1) for wire in wires)
        wave = max(predecessors, default=-1) + 1
        waves.append(wave)
        for wire in wires:
            latest_any_wave[wire] = max(latest_any_wave.get(wire, -1), wave)
            if not diagonal[index]:
                latest_nondiagonal_wave[wire] = max(
                    latest_nondiagonal_wave.get(wire, -1),
                    wave,
                )

    if ownership is not None and len(ownership) <= 1:
        return MPSForwardInstructionSchedule(
            tuple(range(len(instructions))),
            max(waves, default=-1) + 1,
            0,
            instruction_waves=tuple(waves),
        )

    by_wave: dict[int, list[int]] = defaultdict(list)
    for index, wave in enumerate(waves):
        by_wave[int(wave)].append(index)

    owner_by_wire: dict[int, int] | None = None
    if ownership is not None:
        owner_by_wire = {}
        for owner, owned_wires in enumerate(ownership):
            for wire in owned_wires:
                owner_by_wire[int(wire)] = int(owner)

    def _ordered_wave(wave_instructions: list[int]) -> list[int]:
        if owner_by_wire is None:
            return wave_instructions
        one_site: list[int] = []
        local_two_site: dict[int, list[int]] = defaultdict(list)
        boundary_two_site: list[tuple[int, int, int]] = []
        for index in wave_instructions:
            instruction = instructions[index]
            wires = tuple(int(wire) for wire in instruction.wires)
            if len(wires) == 1:
                one_site.append(index)
                continue
            if len(wires) != 2:
                # A dense multi-site operation is kept in place; the MPS
                # executor has already validated arity before scheduling.
                one_site.append(index)
                continue
            left_owner = owner_by_wire.get(wires[0])
            right_owner = owner_by_wire.get(wires[1])
            if left_owner is None or right_owner is None:
                one_site.append(index)
            elif left_owner == right_owner:
                local_two_site[left_owner].append(index)
            else:
                boundary_two_site.append(
                    (min(left_owner, right_owner), max(left_owner, right_owner), index)
                )

        ordered = list(one_site)
        for owner in sorted(local_two_site):
            ordered.extend(local_two_site[owner])

        # Greedily pack boundary gates into rounds with disjoint rank pairs.
        # This exposes independent P2P exchanges without changing the original
        # order inside any rank or pair.
        remaining = list(boundary_two_site)
        while remaining:
            used_ranks: set[int] = set()
            next_remaining: list[tuple[int, int, int]] = []
            for pair in remaining:
                left_owner, right_owner, index = pair
                if left_owner in used_ranks or right_owner in used_ranks:
                    next_remaining.append(pair)
                    continue
                ordered.append(index)
                used_ranks.add(left_owner)
                used_ranks.add(right_owner)
            remaining = next_remaining
        return ordered

    order = tuple(
        index for wave in sorted(by_wave) for index in _ordered_wave(by_wave[wave])
    )
    reordered = sum(
        position != instruction for position, instruction in enumerate(order)
    )
    return MPSForwardInstructionSchedule(
        instruction_order=order,
        wave_count=max(waves, default=-1) + 1,
        reordered_instruction_count=reordered,
        instruction_waves=tuple(waves),
    )


__all__ = ["MPSForwardInstructionSchedule", "plan_mps_forward_schedule"]
