"""Stream distributed two-site actions without retaining a full boundary or halo."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

import torch

from .u1 import Pair
from .u1_mpo import Channel, transitions
from .u1_routes import Shape, balance, route

if TYPE_CHECKING:
    from .u1_sharded import Shard
    from .u1_storage import SweepStorage

_WINDOW_BYTES = 48 << 30
_RECEIVE_BYTES = 28 << 30
_TRANSFER_BYTES = 4608 << 20
_CACHE_BYTES = 5 << 30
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


class _Round:
    """Track distinct input blocks and outbound copies separately for each route."""

    def __init__(self) -> None:
        self.terms: list[Term] = []
        self.reads: set[tuple[int, int, Channel | Pair]] = set()
        self.loads: Counter[tuple[int, int, bool]] = Counter()

    def accept(
        self, term: Term, rank: int, blocks: list[tuple[int, Channel | Pair, int, int]]
    ) -> bool:
        extra: Counter[tuple[int, int, bool]] = Counter()
        for side, key, owner, size in blocks:
            if (side, rank, key) in self.reads:
                continue
            extra[side, rank, False] += size
            if owner != rank:
                extra[side, owner, True] += size
        if self.terms and any(
            self.loads[k] + n > _TRANSFER_BYTES for k, n in extra.items()
        ):
            return False
        self.loads.update(extra)
        self.reads.update((side, rank, key) for side, key, _, _ in blocks)
        self.terms.append(term)
        return True


def _bytes(shape: Shape, width: int) -> int:
    return shape[0] * shape[1] * width


def should_stream(shard: Shard, env: SweepStorage, i: int) -> bool:
    """Select the same path on all ranks before allocating a packed receive."""
    width = shard.mesh.like.element_size()
    if shard.full.size * width > _WINDOW_BYTES:
        return True
    # The output vector alone can underestimate an asymmetric MPO boundary.
    # Inspect only metadata already built for the next binding.
    _, left, _, right = env._layers(i)
    for side, layout in enumerate((left, right)):
        if sum(_bytes(shape, width) for shape in layout.values()) <= _RECEIVE_BYTES:
            continue
        owners = balance(layout, shard.mesh.size)
        incoming = [0] * shard.mesh.size
        seen: set[tuple[int, Channel]] = set()
        for _, dst, lk, rk, _ in transitions(shard.full, env, i, left, right):
            key = (lk, rk)[side]
            rank = shard.placement[dst]
            if owners[key] == rank or (rank, key) in seen:
                continue
            seen.add((rank, key))
            incoming[rank] += _bytes(layout[key], width)
            if incoming[rank] > _RECEIVE_BYTES:
                return True
    return False


class StreamAction:
    """Pack independent outputs into rounds while preserving each output sum order."""

    def __init__(self, shard: Shard, env: SweepStorage, i: int):
        self.shard = shard
        self.env = env
        self.i = i
        self.left, self.a, self.right, self.b = env._layers(i)
        self.shapes = {
            key: (shard.full.left[key[0]], shard.full.right[sum(key)])
            for key in shard.full.parts
        }
        mesh = shard.mesh
        width = mesh.like.element_size()
        owners = balance(self.a, mesh.size), balance(self.b, mesh.size)
        plan = list(transitions(shard.full, env, i, self.a, self.b))
        rounds: list[_Round] = []
        earliest: dict[Pair, int] = defaultdict(int)
        for term in plan:
            src, dst, lk, rk, _ = term
            blocks: list[tuple[int, Channel | Pair, int, int]] = [
                (0, lk, owners[0][lk], _bytes(self.a[lk], width)),
                (1, rk, owners[1][rk], _bytes(self.b[rk], width)),
                (2, src, shard.placement[src], _bytes(self.shapes[src], width)),
            ]
            index = earliest[dst]
            while index < len(rounds) and not rounds[index].accept(
                term, shard.placement[dst], blocks
            ):
                index += 1
            if index == len(rounds):
                rounds.append(_Round())
                rounds[-1].accept(term, shard.placement[dst], blocks)
            earliest[dst] = index
        self.batches = [r.terms for r in rounds]
        # Cache only immutable boundaries. Allocate independent copies so that
        # a retained slice never pins an entire packed receive buffer.
        uses: Counter[tuple[int, int, Channel]] = Counter()
        for _, dst, lk, rk, _ in plan:
            rank = shard.placement[dst]
            uses[rank, 0, lk] += 1
            uses[rank, 1, rk] += 1
        self.keep: set[tuple[int, int, Channel]] = set()
        remaining = [_CACHE_BYTES] * mesh.size
        for (rank, side, key), count in uses.most_common():
            size = _bytes((self.a, self.b)[side][key], width)
            if count > 1 and size <= remaining[rank]:
                self.keep.add((rank, side, key))
                remaining[rank] -= size
        self.cached: tuple[dict[Channel, torch.Tensor], dict[Channel, torch.Tensor]] = (
            {},
            {},
        )
        self.ready: set[tuple[int, int, Channel]] = set()
        name = "peak_local_action_cache_bytes"
        mesh.storage[name] = max(
            mesh.storage.get(name, 0), _CACHE_BYTES - remaining[mesh.rank]
        )

    def _apply(
        self, batch: list[Term], local: dict[Pair, torch.Tensor], out: torch.Tensor
    ) -> None:
        shard = self.shard
        lhs: dict[Channel, set[int]] = defaultdict(set)
        rhs: dict[Channel, set[int]] = defaultdict(set)
        readers: dict[Pair, set[int]] = defaultdict(set)
        for src, dst, lk, rk, _ in batch:
            rank = shard.placement[dst]
            if (rank, 0, lk) not in self.ready:
                lhs[lk].add(rank)
            if (rank, 1, rk) not in self.ready:
                rhs[rk].add(rank)
            readers[src].add(rank)
        left = (
            self.env._inputs(self.left, self.a, lhs, self.i == 0, "action")
            if lhs
            else {}
        )
        right = (
            self.env._inputs(
                self.right, self.b, rhs, self.i == self.env.state.n_qubits - 2, "action"
            )
            if rhs
            else {}
        )
        blocks = route(shard.mesh, local, self.shapes, shard.placement, readers, "halo")
        for side, (requested, values) in enumerate(((lhs, left), (rhs, right))):
            for key, ranks in requested.items():
                for rank in ranks:
                    entry = rank, side, key
                    if entry in self.keep:
                        if rank == shard.mesh.rank:
                            self.cached[side][key] = values[key].clone()
                        self.ready.add(entry)
        left = self.cached[0] | left
        right = self.cached[1] | right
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
