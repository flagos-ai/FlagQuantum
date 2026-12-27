"""Construct sparse zero-state shards at a simultaneous layout change."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ...forward_sweep import _ShardedForwardSweep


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
    parts = 0
    consumed = 0

    def submit(self, sweep: _ShardedForwardSweep) -> bool:
        # Each old rank axis was zero. Its replacement therefore has
        # support only in sector zero. The three sources are leading
        # axes, so every copy uses disjoint contiguous slices.
        source = sum(
            ((sweep.rank >> (2 - i)) & 1) << (2 - axis)
            for i, axis in enumerate(self.local)
        )
        sectors = sweep.shard_state.amplitudes.view(8, -1)
        if source:
            sectors[0].copy_(sectors[source])
        sectors[1:].zero_()
        sweep.persistent_mapping[:] = self.mapping
        return False


def _boundary(sweep: _ShardedForwardSweep) -> tuple[int, LocalProjection] | None:
    from ...forward import _ket_checkpoint_mode

    if (
        (sweep.world_size, sweep.local_world_size) != (8, 4)
        or not sweep.forward_only
        or sweep.dtype != torch.complex64
        or len(sweep.swaps_before) != 1
        or _ket_checkpoint_mode() == "all"
    ):
        return None
    stop, swaps = next(iter(sweep.swaps_before.items()))
    n = sweep.ir.n_wires
    if not 0 < stop <= 256 or stop >= len(sweep.ir.instructions) or len(swaps) != 3:
        return None
    ordered = sorted(swaps, key=lambda s: s.sharded_physical_qubit)
    local = [s.local_physical_qubit for s in ordered]
    if sorted(local) != [0, 1, 2] or [
        s.sharded_physical_qubit for s in ordered
    ] != list(range(n - 3, n)):
        return None
    mapping = list(range(n))
    for swap in ordered:
        a, b = swap.local_logical_qubit, swap.sharded_logical_qubit
        if (a, b) != (swap.local_physical_qubit, swap.sharded_physical_qubit):
            return None
        mapping[a], mapping[b] = b, a
    return stop, LocalProjection(tuple(mapping), tuple(local))


def local_projection(sweep: _ShardedForwardSweep) -> LocalProjection | None:
    """All processes can evolve the same local prefix in their existing shards."""
    entry = _boundary(sweep)
    if entry is None:
        return None
    stop, projection = entry
    local = sweep.ir.n_wires - 3
    for g in sweep.ir.instructions[:stop]:
        if (
            g.matrix is not None
            or g.metadata
            or not g.wires
            or any(w < 0 or w >= local for w in g.wires)
            or len(set(g.wires)) != len(g.wires)
        ):
            return None
        if g.name in ("cx", "cz") and len(g.wires) == 2 and not g.params:
            continue
        if not (
            (g.name in ("rx", "ry", "rz") and len(g.wires) == 1)
            or (g.name in ("crx", "cry", "crz") and len(g.wires) == 2)
        ):
            return None
        if set(g.params) != {"theta"}:
            return None
        theta = g.params["theta"]
        if type(theta) not in (float, int) or not abs(theta) <= 8:
            return None
    return projection


def initial_sectors(sweep: _ShardedForwardSweep) -> InitialSectors | None:
    """Select by literal circuit and layout alone, even on a replay cache miss."""
    entry = _boundary(sweep)
    if entry is None:
        return None
    stop, projection = entry
    n = sweep.ir.n_wires
    gates = sweep.ir.instructions[:stop]
    active = sorted({w for g in gates for w in g.wires})
    width = len(active)
    if not 3 <= width <= min(n - 3, 12) or active != list(range(width)):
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
        state.permute(*projection.local, *range(3, width)).reshape(8, -1).contiguous()
    )
    return InitialSectors(stop, width, projection.mapping, values)
