"""Construct sparse zero-state shards at a simultaneous layout change."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from flagquantum.core.operators.schema import get_operator_schema

if TYPE_CHECKING:
    from collections.abc import Sequence

    from flagquantum.core.ir.circuit import CircuitIR, Instruction

    from ...forward_sweep import _ShardedForwardSweep
    from ...layout import StatevectorLayoutSwap


@dataclass(frozen=True)
class InitialSectors:
    stop: int
    width: int
    mapping: tuple[int, ...]
    values: torch.Tensor

    def write(self, sweep: _ShardedForwardSweep) -> None:
        # All qubits outside the active set started at zero. The old rank
        # qubits become the leading local axes and remain zero as well.
        state = sweep.shard_state.amplitudes
        row = self.values[sweep.rank]
        state.view(1 << self.width, -1)[: row.numel(), 0].copy_(row)
        sweep.persistent_mapping[:] = self.mapping
        sweep.index = sweep.local_count = self.stop


@dataclass(frozen=True)
class LocalProjection:
    """Select a sector of a common local state at the first layout change."""

    mapping: tuple[int, ...]
    local: tuple[int, ...]
    rank_bits: tuple[int, ...]
    rank_width: int
    stop: int
    only_boundary: bool
    parts = 0
    consumed = 0

    @property
    def leading(self) -> bool:
        return sorted(self.local) == list(range(self.rank_width))

    def submit(self, sweep: _ShardedForwardSweep) -> bool:
        state = sweep.shard_state.amplitudes
        # Unswapped rank bits still contain zero. An owner requiring a one
        # on any of those axes has no support until a later exchange.
        if sweep.rank & ~sum(1 << bit for bit in self.rank_bits):
            state.zero_()
        elif self.leading:
            source = sum(
                ((sweep.rank >> bit) & 1) << (self.rank_width - 1 - axis)
                for axis, bit in zip(self.local, self.rank_bits, strict=True)
            )
            sectors = state.view(1 << self.rank_width, -1)
            if source:
                sectors[0].copy_(sectors[source])
            sectors[1:].zero_()
        else:
            # Each selected rank bit moves to a distinct local axis. Keep
            # the requested slice at index zero and clear its complement.
            width = len(self.mapping) - self.rank_width
            for axis, bit in zip(self.local, self.rank_bits, strict=True):
                pair = state.view(-1, 2, 1 << (width - 1 - axis))
                if sweep.rank & (1 << bit):
                    pair[:, 0].copy_(pair[:, 1])
                pair[:, 1].zero_()
        sweep.persistent_mapping[:] = self.mapping
        return False


def _boundary(
    sweep: _ShardedForwardSweep, *, single_host: bool = False
) -> tuple[int, LocalProjection] | None:
    from ...forward import _ket_checkpoint_mode

    if (
        (
            not single_host
            and (sweep.world_size, sweep.local_world_size) not in ((4, 2), (8, 4))
        )
        or not sweep.forward_only
        or sweep.dtype != torch.complex64
        or not sweep.swaps_before
        or _ket_checkpoint_mode() == "all"
    ):
        return None
    stop = min(sweep.swaps_before)
    return projection_boundary(
        sweep.ir,
        stop,
        sweep.swaps_before[stop],
        len(sweep.swaps_before) == 1,
        rank_width=sweep.world_size.bit_length() - 1,
    )


def projection_boundary(
    ir: CircuitIR,
    stop: int,
    group: Sequence[StatevectorLayoutSwap],
    only_boundary: bool,
    *,
    rank_width: int,
    max_stop: int = 512,
) -> tuple[int, LocalProjection] | None:
    """Check the same layout constraints during placement and execution."""
    swaps = sorted(group, key=lambda s: s.sharded_physical_qubit)
    n = ir.n_wires
    if (
        not 0 < stop <= max_stop
        or stop >= len(ir.instructions)
        or not 1 <= len(swaps) <= rank_width
    ):
        return None
    local = tuple(s.local_physical_qubit for s in swaps)
    bits = tuple(n - 1 - s.sharded_physical_qubit for s in swaps)
    if (
        len(set(local)) != len(swaps)
        or len(set(bits)) != len(swaps)
        or any(not 0 <= a < n - rank_width for a in local)
        or any(not 0 <= b < rank_width for b in bits)
    ):
        return None
    mapping = list(range(n))
    for swap in swaps:
        a, b = swap.local_logical_qubit, swap.sharded_logical_qubit
        if (a, b) != (swap.local_physical_qubit, swap.sharded_physical_qubit):
            return None
        mapping[a], mapping[b] = b, a
    return stop, LocalProjection(
        tuple(mapping), local, bits, rank_width, stop, only_boundary
    )


def local_projection(sweep: _ShardedForwardSweep) -> LocalProjection | None:
    """All processes can evolve the same local prefix in their existing shards."""
    single_host = sweep.world_size == sweep.local_world_size
    if single_host and (
        sweep.world_size not in (2, 4, 8)
        or sweep.ir.n_wires - (sweep.world_size.bit_length() - 1) < 23
        or sweep.backend != "nccl"
    ):
        return None
    entry = _boundary(sweep, single_host=single_host)
    if entry is None:
        return None
    stop, projection = entry
    local = sweep.ir.n_wires - projection.rank_width
    if single_host and not projection.leading:
        # A long eight-rank sweep can displace the leading axis to expose
        # independent tiles. Retain local projection for the resulting full
        # cut when every slice still has at least 32 contiguous amplitudes.
        if not (
            local == 29
            and projection.rank_width == 3
            and len(projection.local) == 3
            and {1, 2}.issubset(projection.local)
            and max(projection.local) < local - 5
            and not projection.only_boundary
            and 2048 < len(sweep.ir.instructions) <= 4096
        ):
            return None
    if not all(projection_gate(g, local) for g in sweep.ir.instructions[:stop]):
        return None
    return projection


def projection_gate(
    g: Instruction, local: int, order: tuple[int, ...] | None = None
) -> bool:
    """Whether a literal gate can run on the common local state."""
    if (
        g.matrix is not None
        or g.metadata
        or not g.wires
        or any(not 0 <= (order[w] if order is not None else w) < local for w in g.wires)
        or len(set(g.wires)) != len(g.wires)
    ):
        return False
    # The prefix runs through the ordinary local executor. Its state is
    # identical on every rank for any built-in local unitary with literal
    # parameters. Never read a device tensor to decide on a collective.
    schema = get_operator_schema(g.name)
    return (
        schema is not None
        and schema.unitary
        and schema.arity == len(g.wires) <= 2
        and g.params.keys() == set(schema.parameters)
        and all(type(v) in (float, int) and abs(v) <= 8 for v in g.params.values())
    )


def initial_sectors(sweep: _ShardedForwardSweep) -> InitialSectors | None:
    """Select by literal circuit and layout alone, even on a replay cache miss."""
    entry = _boundary(sweep)
    if entry is None:
        return None
    stop, projection = entry
    # Keep the small dense initializer bounded independently of projection.
    if stop > 256 or not projection.leading or not projection.only_boundary:
        return None
    n = sweep.ir.n_wires
    gates = sweep.ir.instructions[:stop]
    active = sorted({w for g in gates for w in g.wires})
    width = len(active)
    bits = projection.rank_width
    if not bits <= width <= min(n - bits, 12) or active != list(range(width)):
        return None
    for g in gates:
        if g.matrix is not None or g.metadata:
            return None
        if g.name == "cx" and len(set(g.wires)) == len(g.wires) == 2 and not g.params:
            continue
        if (
            g.name not in ("rx", "ry", "rz")
            or len(g.wires) != 1
            or set(g.params) != {"theta"}
        ):
            return None
        theta = g.params["theta"]
        if type(theta) not in (float, int) or not abs(theta) <= 8:
            return None

    # Only the small prefix is replicated. Use the prepared device matrices
    # and explicit reduction so the result does not depend on TF32 settings.
    state = sweep.matrices[0].new_zeros((2,) * width)
    state.view(-1)[0] = 1
    for i, g in enumerate(gates):
        front = tuple(range(len(g.wires)))
        block = state.movedim(g.wires, front)
        matrix = sweep.matrices[i]
        inputs = block.reshape(matrix.shape[0], -1)
        result = (matrix.unsqueeze(-1) * inputs).sum(1)
        state = result.view(block.shape).movedim(front, g.wires)
    values = (
        state.permute(*projection.local, *range(bits, width))
        .reshape(1 << bits, -1)
        .contiguous()
    )
    return InitialSectors(stop, width, projection.mapping, values)
