"""Stream distributed two-site actions without retaining a full boundary or halo."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import TYPE_CHECKING

import torch

from .u1 import Pair
from .u1_mpo import Channel, transitions
from .u1_routes import route

if TYPE_CHECKING:
    from .u1_sharded import Shard
    from .u1_storage import SweepStorage

_WINDOW_BYTES = 48 << 30
_TRANSFER_BYTES = 8 << 30
_PRODUCT_BYTES = 128 << 20
Term = tuple[Pair, Pair, Channel, Channel, complex]


def _add(
    out: torch.Tensor,
    left: torch.Tensor,
    x: torch.Tensor,
    right: torch.Tensor,
    weight: complex,
) -> None:
    rows = max(1, _PRODUCT_BYTES // (x.size(1) * x.element_size()))
    for start in range(0, out.size(0), rows):
        part = slice(start, start + rows)
        out[part].addmm_(left[part] @ x, right.T, alpha=weight)


class StreamAction:
    """Preplan identical rounds on every rank, with one term per output owner."""

    def __init__(self, shard: Shard, env: SweepStorage, i: int):
        self.shard = shard
        self.env = env
        self.i = i
        self.left, self.a, self.right, self.b = env._layers(i)
        self.shapes = {
            key: (shard.full.left[key[0]], shard.full.right[sum(key)])
            for key in shard.full.parts
        }
        queues: list[deque[Term]] = [deque() for _ in range(shard.mesh.size)]
        for term in transitions(shard.full, env, i, self.a, self.b):
            queues[shard.placement[term[1]]].append(term)
        self.batches: list[list[Term]] = []
        while any(queues):
            batch: list[Term] = []
            used = 0
            for queue in queues:
                if not queue:
                    continue
                src, _, lk, rk, _ = queue[0]
                # Each of the three transfers finishes before the next begins.
                size = (
                    max(m * n for m, n in (self.shapes[src], self.a[lk], self.b[rk]))
                    * shard.mesh.like.element_size()
                )
                if batch and used + size > _TRANSFER_BYTES:
                    continue
                used += size
                batch.append(queue.popleft())
            self.batches.append(batch)

    def _apply(
        self, batch: list[Term], local: dict[Pair, torch.Tensor], out: torch.Tensor
    ) -> None:
        shard = self.shard
        lhs: dict[Channel, set[int]] = defaultdict(set)
        rhs: dict[Channel, set[int]] = defaultdict(set)
        readers: dict[Pair, set[int]] = defaultdict(set)
        for src, dst, lk, rk, _ in batch:
            rank = shard.placement[dst]
            lhs[lk].add(rank)
            rhs[rk].add(rank)
            readers[src].add(rank)
        left = self.env._inputs(self.left, self.a, lhs, self.i == 0, "action")
        right = self.env._inputs(
            self.right, self.b, rhs, self.i == self.env.state.n_qubits - 2, "action"
        )
        blocks = route(shard.mesh, local, self.shapes, shard.placement, readers, "halo")
        for src, dst, lk, rk, weight in batch:
            if shard.placement[dst] == shard.mesh.rank:
                _add(
                    shard.vector.view(out, dst),
                    left[lk],
                    blocks[src],
                    right[rk],
                    weight,
                )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        mesh = self.shard.mesh
        local = {key: self.shard.vector.view(x, key) for key in self.shard.vector.parts}
        out = torch.zeros_like(x)
        for batch in self.batches:
            self._apply(batch, local, out)
        mesh.sent += mesh.transfers.pop("halo_sent_bytes", 0)
        mesh.received += mesh.transfers.pop("halo_received_bytes", 0)
        return out
