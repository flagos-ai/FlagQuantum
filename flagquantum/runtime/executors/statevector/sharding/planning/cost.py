"""Shared estimates for local passes and rank exchanges, in microseconds."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR

    from ...layout import PersistentStatevectorLayoutPlan


# A100 probe of the 2..8 bit passes. Entries are registers/thread, shared
# bytes/block and relative time with the lowest address bit in the tile.
_RESOURCES = (
    (32, 0, 1.1),
    (32, 0, 1.1),
    (32, 1024, 1.1),
    (40, 0, 1.6),
    (64, 4096, 2.3),
    (64, 4096, 2.3),
    (64, 4096, 2.4),
    (64, 4096, 1.6),
    (125, 8192, 1.4),
)


@dataclass(frozen=True)
class ShardCost:
    """A ranking model, not an elapsed-time guarantee.

    Effective A100 bandwidths in bytes per microsecond. Only the local
    scheduler may account for missing cubins. Placement must agree across
    ranks regardless of local compilation state.
    """

    local_bits: int
    memory: float = 1_340_000
    link: float = 180_000
    launch: float = 28.0
    local_replay: bool = False
    cross_node_rank_bits: frozenset[int] = frozenset()
    cross_node_scale: float = 4.0
    state_dtype: torch.dtype = torch.complex64

    def __post_init__(self) -> None:
        bits = frozenset(int(bit) for bit in self.cross_node_rank_bits)
        if any(bit < 0 for bit in bits):
            raise ValueError("cross-node rank bits must be non-negative")
        if self.cross_node_scale <= 0:
            raise ValueError("cross_node_scale must be positive")
        if self.state_dtype not in (torch.complex64, torch.complex128):
            raise ValueError("state_dtype must be complex64 or complex128")
        object.__setattr__(self, "cross_node_rank_bits", bits)

    @classmethod
    def for_topology(
        cls,
        local_bits: int,
        *,
        world_size: int,
        local_world_size: int | None = None,
        memory: float = 1_340_000,
        link: float = 180_000,
        launch: float = 28.0,
        local_replay: bool = False,
        cross_node_scale: float = 4.0,
        state_dtype: torch.dtype = torch.complex64,
    ) -> ShardCost:
        """Price rank-address links that cross a node boundary.

        Rank address bit zero is the least significant distributed rank bit.
        Bits at or above ``log2(local_world_size)`` change the node index.
        """
        world = int(world_size)
        local = world if local_world_size is None else int(local_world_size)
        if (
            world < 1
            or local < 1
            or world & (world - 1)
            or local & (local - 1)
            or world % local
        ):
            raise ValueError(
                "world_size and local_world_size must be powers of two with "
                "local_world_size dividing world_size"
            )
        rank_bits = world.bit_length() - 1
        local_rank_bits = local.bit_length() - 1
        return cls(
            local_bits,
            cross_node_rank_bits=frozenset(range(local_rank_bits, rank_bits)),
            memory=memory,
            link=link,
            launch=launch,
            local_replay=local_replay,
            cross_node_scale=cross_node_scale,
            state_dtype=state_dtype,
        )

    @property
    def shard_bytes(self) -> int:
        return self.state_dtype.itemsize << self.local_bits

    def exchange(self, half_shards: int) -> float:
        # One pack and one unpack per exchanged half.
        return half_shards * (
            self.launch + self.shard_bytes * (0.5 / self.link + 2 / self.memory)
        )

    def tile(self, bits: tuple[int, ...], *, bridge: bool = False) -> float:
        # Only the two lowest address bits affect the alignment penalty.
        alignment_class = 0 if 0 in bits else (1 if 1 in bits else 2)
        return self._tile_cost(len(bits), alignment_class, bridge)

    @lru_cache(maxsize=512)
    def _tile_cost(self, width: int, alignment_class: int, bridge: bool) -> float:
        registers, shared, strided = _RESOURCES[width]
        # Conservative CTA residency proxy. Don't add shared and register
        # penalties when the same limiting resource determines occupancy.
        resident = min(16, 65536 // (128 * registers), 163840 // max(1, shared))
        pressure: float = max(1.0, (8 / max(1, resident)) ** 0.07)
        alignment = (
            strided if alignment_class == 0 else (1.12 if alignment_class == 1 else 1.0)
        )
        # Warm A100 shard probes at 256 MiB and 2 GiB. Low-bit
        # penalties shrink as streaming bandwidth saturates. Price a
        # padded bridge at full cost, regardless of useful gate count.
        if self.local_replay and width in (2, 4, 6, 8):
            small = min(1.0, (256 << 20) / self.shard_bytes)
            if bridge:
                pressure = 1.03
                alignment = 1.1 if alignment_class < 2 else 1.0
            else:
                penalty = {2: 0.10, 4: 0.09, 6: 0.15, 8: 0.18}[width]
                pressure = 1.02 if width == 8 else 1.0
                alignment = 1.0 + (penalty * small if alignment_class < 2 else 0)
        return (
            self.launch
            + 2
            * self.shard_bytes
            / self.memory
            * alignment
            * pressure
            * (1.12 if bridge else 1.0)
        )

    def schedule(
        self,
        groups: tuple[tuple[int, ...], ...],
        bits: tuple[tuple[int, ...], ...],
        missing: frozenset[int] = frozenset(),
    ) -> float:
        cost = 0.0
        used: set[int] = set()
        for group in groups:
            bridge = len(group) == 6
            axes = tuple(b for i in group[:4] for b in bits[i])
            cost += self.tile(axes, bridge=bridge)
            if missing:
                used.add(9 if bridge else len(axes))
        if not missing:
            return cost
        # Amortized startup prior, once per distinct unavailable variant.
        # Warm JIT caches can be much cheaper, so keep the penalty bounded.
        return cost + len(used & missing) * min(0.5 * self.tile((3, 4)), 100.0)

    def layout(
        self,
        ir: CircuitIR,
        half_shards: int,
        plan: PersistentStatevectorLayoutPlan | None = None,
    ) -> float:
        """Estimate local groups between exchanges without building matrices."""
        cost = self.exchange(half_shards)
        mapping = tuple(range(ir.n_wires))
        segments = (
            ((0, len(ir.instructions), mapping),)
            if plan is None
            else tuple(
                (s.start_instruction, s.stop_instruction, s.logical_to_physical)
                for s in plan.segments
            )
        )
        for start, stop, mapping in segments:
            active: set[int] = set()
            gates = 0
            for gate in ir.instructions[start:stop]:
                bits = {self.local_bits - 1 - mapping[q] for q in gate.wires}
                if any(bit < 0 for bit in bits):
                    gates = 0
                    if active:
                        cost += self.tile(tuple(active))
                        active.clear()
                    continue
                if gates >= 12 or len(active | bits) > 8:
                    gates = 0
                    cost += self.tile(tuple(active))
                    active.clear()
                gates += 1
                active.update(bits)
            if active:
                cost += self.tile(tuple(active))
        return cost
