"""Charge-owned two-site solves with replicated sweep boundaries."""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict

import torch
import torch.distributed as dist

from ..numerics.matrix_free.lanczos import RitzPair, lowest_ritz_pair
from . import u1_mpo
from .u1 import Bond, Pair, Site, U1State, Window
from .u1_batch import FactoredAction
from .u1_factorization import select_ranks


class Mesh:
    """Track logical collective inputs for a caller-owned process group."""

    def __init__(self, group: dist.ProcessGroup, like: torch.Tensor, settings: object):
        self.group = group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        self.like = like
        self.calls = self.reduced = self.sent = self.received = 0
        self.peak = 0
        self.ownership: dict[int, int] = {}
        self.loads: list[int] = []
        self.local_size = int(os.getenv("LOCAL_WORLD_SIZE", str(self.size)))
        if self.size < 2 or self.local_size != self.size:
            raise ValueError("Expected a single node with at least two ranks.")
        self.agree(settings)

    def agree(self, settings: object) -> None:
        """Reject divergent collective plans before exchanging variable sizes."""
        digest = hashlib.sha256(repr(settings).encode()).digest()
        check = torch.tensor(list(digest), device=self.like.device, dtype=torch.int64)
        total = self.sum(check.clone())
        # A second reduction propagates the failure even if one rank
        # happened to supply the mean of the digests.
        mismatch = int(not torch.equal(total, check * self.size))
        if self.sum(check.new_tensor(mismatch)).item():
            raise ValueError("DMRG settings must agree across ranks.")

    def synchronize_start(self, state: U1State) -> None:
        """Use group rank zero's validated warm start on all devices."""
        self.agree((state.bonds, [sorted(site) for site in state.blocks]))
        for i, site in enumerate(state.blocks):
            keys = sorted(site)
            packed = torch.cat([site[k].reshape(-1) for k in keys])
            if self.rank:
                packed.zero_()
            self.sum(packed)
            blocks = torch.split(packed, [site[k].numel() for k in keys])
            state.blocks[i] = {
                k: block.view_as(site[k]) for k, block in zip(keys, blocks, strict=True)
            }

    def sum(self, x: torch.Tensor) -> torch.Tensor:
        value = x.resolve_conj().contiguous()
        self.calls += 1
        self.reduced += value.numel() * value.element_size()
        dist.all_reduce(
            torch.view_as_real(value) if value.is_complex() else value, group=self.group
        )
        return value

    def report(self) -> dict[str, object]:
        return dict(
            world_size=self.size,
            local_world_size=self.local_size,
            node_count=1,
            rank=self.rank,
            rank_ownership=self.ownership,
            peak_window_elements_by_rank=self.loads,
            memory={"peak_local_vector_bytes": self.peak * self.like.element_size()},
            communication={
                "collectives": self.calls,
                "all_reduce_input_bytes": self.reduced,
                "halo_sent_bytes": self.sent,
                "halo_received_bytes": self.received,
            },
            blockers=[
                "Replicated MPS, MPO environments and final variance",
                "Single-node complex128 Lanczos only",
            ],
        )


def _middle(key: Pair) -> int:
    return key[0] + key[1]


def _pack(full: Window, keys: list[Pair]) -> Window:
    local = Window(full.left, full.right)
    local.parts.clear()
    local.size = 0
    for key in keys:
        part = full.parts[key]
        end = local.size + part.stop - part.start
        local.parts[key] = slice(local.size, end)
        local.size = end
    return local


class Shard:
    """Place each middle charge on one rank, including its full SVD."""

    def __init__(self, mesh: Mesh, full: Window):
        self.mesh = mesh
        self.full = full
        costs: dict[int, int] = defaultdict(int)
        for key, part in full.parts.items():
            costs[_middle(key)] += part.stop - part.start
        self.owner = {}
        loads = [0] * mesh.size
        for m in sorted(costs, key=lambda m: (-costs[m], m)):
            rank = loads.index(min(loads))
            self.owner[m] = rank
            loads[rank] += costs[m]
        mesh.peak = max(mesh.peak, loads[mesh.rank])
        if full.size > sum(mesh.loads):
            mesh.loads = loads
            mesh.ownership = self.owner
        self.local = _pack(
            full, [k for k in full.parts if self.owner[_middle(k)] == mesh.rank]
        )
        self.charges = sorted(costs)
        self.widths = [
            min(
                sum(full.left.get(m - p, 0) for p in (0, 1)),
                sum(full.right.get(m + p, 0) for p in (0, 1)),
            )
            for m in self.charges
        ]
        self.full_rank = sum(self.widths)
        self.bond: Bond = {}

    def norm(self, matrices: list[torch.Tensor]) -> torch.Tensor:
        self.bond = dict(zip(self.charges, self.widths, strict=True))
        squared = self.mesh.like.real.new_zeros(())
        for x in matrices:
            squared.add_(x.norm().square())
        return self.mesh.sum(squared).sqrt()

    def select(
        self, spectra: list[torch.Tensor], cap: int, cutoff: float
    ) -> tuple[float, float, list[int]]:
        packed = self.mesh.like.real.new_zeros(self.full_rank)
        source = iter(spectra)
        for m, part in zip(self.charges, torch.split(packed, self.widths), strict=True):
            if self.owner[m] == self.mesh.rank:
                part.copy_(next(source))
        norm, loss, ranks = select_ranks(
            list(torch.split(self.mesh.sum(packed), self.widths)), cap, cutoff
        )
        self.bond = {m: k for m, k in zip(self.charges, ranks, strict=True) if k}
        return (
            norm,
            loss,
            [
                k
                for m, k in zip(self.charges, ranks, strict=True)
                if self.owner[m] == self.mesh.rank
            ],
        )

    def split(
        self,
        x: torch.Tensor,
        cap: int,
        cutoff: float,
        move_left: bool,
        counts: dict[str, int],
    ) -> tuple[Site, Site, Bond, float]:
        first, second, _, loss = self.local.split(
            x, cap, cutoff, move_left, counts=counts, group=self
        )
        shapes: dict[tuple[int, int, int], tuple[int, int]] = {}
        for m, k in self.bond.items():
            for p in (0, 1):
                if m - p in self.full.left:
                    shapes[0, m - p, p] = (self.full.left[m - p], k)
                if m + p in self.full.right:
                    shapes[1, m, p] = (k, self.full.right[m + p])
        # Replicate retained site factors only. Discarded vectors stay local.
        data = self.mesh.like.new_zeros(sum(a * b for a, b in shapes.values()))
        offset = 0
        for (side, q, p), (a, b) in shapes.items():
            site = (first, second)[side]
            part = data[offset : offset + a * b].view(a, b)
            if (q, p) in site:
                part.copy_(site[q, p])
            site[q, p] = part
            offset += a * b
        self.mesh.sum(data)
        # Every rank needs identical iteration order in subsequent contractions.
        return (
            dict(sorted(first.items())),
            dict(sorted(second.items())),
            self.bond,
            loss,
        )

    def solve(
        self,
        env: u1_mpo.Environments,
        i: int,
        perturb: torch.Generator | None,
        iterations: int,
        dim: int | None,
        tolerance: float,
    ) -> RitzPair:
        theta = self.local.join(env.state.blocks[i], env.state.blocks[i + 1])
        if perturb is not None:
            noise = torch.empty_like(theta).normal_(generator=perturb)
            theta.add_(0.01 * noise / self.mesh.sum(noise.norm().square()).sqrt())
        action = Exchange(self, env, i)
        return lowest_ritz_pair(
            action,
            theta,
            max_iterations=iterations,
            krylov_dim=dim,
            tolerance=tolerance,
            global_size=self.full.size,
            reduce_sum=self.mesh.sum,
        )


class Exchange:
    """Exchange each remote source block once per destination and matvec."""

    def __init__(self, shard: Shard, env: u1_mpo.Environments, i: int):
        self.mesh = mesh = shard.mesh
        self.size = shard.local.size
        left, right = env.outside(i)
        paths = u1_mpo.paths(shard.full, env, i, left, right)
        routes: dict[tuple[int, int], set[Pair]] = defaultdict(set)
        targets = []
        for path in paths:
            source, target = path[:2]
            a, b = shard.owner[_middle(source)], shard.owner[_middle(target)]
            if a != b:
                routes[a, b].add(source)
            if b == mesh.rank:
                targets.append(path)
        self.exchange = bool(routes)
        self.send: list[slice] = []
        ghosts: list[Pair] = []
        self.inputs: list[int] = []
        self.outputs: list[int] = []
        for peer in range(mesh.size):
            outgoing = [shard.local.parts[k] for k in sorted(routes[mesh.rank, peer])]
            self.send.extend(outgoing)
            self.inputs.append(sum(2 * (s.stop - s.start) for s in outgoing))
            incoming = sorted(routes[peer, mesh.rank])
            ghosts.extend(incoming)
            self.outputs.append(
                sum(
                    2 * (shard.full.parts[k].stop - shard.full.parts[k].start)
                    for k in incoming
                )
            )
        layout = _pack(shard.full, list(shard.local.parts) + ghosts)
        self.apply = FactoredAction(
            layout,
            targets,
            [x for (ch, _), x in left.items() if ch == "start"],
            [x for (ch, _), x in right.items() if ch == "done"],
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not self.exchange:
            return self.apply(x)
        send = torch.cat([x[s] for s in self.send]) if self.send else x.new_empty(0)
        recv = x.new_empty(sum(self.outputs) // 2)
        dist.all_to_all_single(
            torch.view_as_real(recv).flatten(),
            torch.view_as_real(send).flatten(),
            self.outputs,
            self.inputs,
            group=self.mesh.group,
        )
        self.mesh.sent += send.numel() * send.element_size()
        self.mesh.received += recv.numel() * recv.element_size()
        self.mesh.calls += 1
        return self.apply(torch.cat([x, recv]))[: self.size]
