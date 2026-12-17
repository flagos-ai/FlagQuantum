"""Shared estimates for local passes and rank exchanges, in microseconds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR

    from .layout import PersistentStatevectorLayoutPlan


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

    @property
    def shard_bytes(self) -> int:
        return 8 << self.local_bits

    def exchange(self, half_shards: int) -> float:
        # One pack and one unpack per exchanged half.
        return half_shards * (
            self.launch + self.shard_bytes * (0.5 / self.link + 2 / self.memory)
        )

    def tile(self, bits: tuple[int, ...], *, bridge: bool = False) -> float:
        width = len(bits)
        registers, shared, strided = _RESOURCES[width]
        # Conservative CTA residency proxy. Don't add shared and register
        # penalties when the same limiting resource determines occupancy.
        resident = min(16, 65536 // (128 * registers), 163840 // max(1, shared))
        pressure = max(1.0, (8 / max(1, resident)) ** 0.07)
        alignment = strided if 0 in bits else (1.12 if 1 in bits else 1.0)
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
        used = set()
        for group in groups:
            bridge = len(group) == 6
            axes = tuple(b for i in group[:4] for b in bits[i])
            cost += self.tile(axes, bridge=bridge)
            used.add(9 if bridge else len(axes))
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
