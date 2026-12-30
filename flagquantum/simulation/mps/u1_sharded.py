"""Charge-owned two-site solves with distributed sweep storage."""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from ..numerics.matrix_free.lanczos import RitzPair, lowest_ritz_pair

if TYPE_CHECKING:
    from .u1_storage import SweepStorage
from . import u1_jacobi, u1_panels, u1_stream, u1_tiles
from .u1 import Bond, Pair, Site, Window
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
        self.transfers: dict[str, int] = defaultdict(int)
        self.storage: dict[str, int] = {}
        self.peak = 0
        self.ownership: dict[int, int] = {}
        self.loads: list[int] = []
        self.tiles: list[list[int]] = []
        self.tiled_windows = 0
        self.factor_peak = 0
        self.halo_saved = 0
        self.whole_peak = 0
        self.panel_charges = 0
        self.panel_retries = 0
        self.jacobi_residual = 0.0
        self.jacobi_charges = self.jacobi_sweeps = self.jacobi_pivot = 0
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
            krylov_ownership=self.tiles,
            tiled_windows=self.tiled_windows,
            panel_charges=self.panel_charges,
            panel_retries=self.panel_retries,
            jacobi_charges=self.jacobi_charges,
            max_jacobi_relative_offdiagonal=self.jacobi_residual,
            jacobi_sweeps=self.jacobi_sweeps,
            peak_local_jacobi_pivot=self.jacobi_pivot,
            estimated_halo_avoided_bytes=self.halo_saved * self.like.element_size(),
            peak_window_elements_by_rank=self.loads,
            memory={
                "peak_local_whole_charge_bytes": self.whole_peak
                * self.like.element_size(),
                "peak_local_factor_input_bytes": self.factor_peak
                * self.like.element_size(),
                "peak_local_vector_bytes": self.peak * self.like.element_size(),
                **self.storage,
            },
            communication={
                **self.transfers,
                "collectives": self.calls,
                "all_reduce_input_bytes": self.reduced,
                "halo_sent_bytes": self.sent,
                "halo_received_bytes": self.received,
            },
            blockers=[
                "Replicated input and returned MPS",
                "Each Jacobi pivot and standard SVD stays on one rank",
                "Single-node double-precision Lanczos only",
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
    """Use separate layouts for repeated matvecs and whole-charge splits."""

    def __init__(
        self, mesh: Mesh, full: Window, env: SweepStorage | None = None, i: int = 0
    ):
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
        mesh.whole_peak = max(mesh.whole_peak, loads[mesh.rank])
        self.saved = 0
        self.placement, vector_loads = u1_tiles.plan(full, self.owner, loads)
        self.tiled = vector_loads != loads
        mesh.tiled_windows += int(self.tiled)
        if self.tiled and env is not None:
            self.saved = u1_tiles.improve_halo(
                full, self.placement, vector_loads, env.links(i, full)
            )
        loads = vector_loads
        mesh.peak = max(mesh.peak, loads[mesh.rank])
        if full.size > sum(mesh.loads):
            mesh.loads = loads
            mesh.ownership = self.owner
            mesh.tiles = [[*k, self.placement[k]] for k in full.parts]
        self.local = _pack(
            full, [k for k in full.parts if self.owner[_middle(k)] == mesh.rank]
        )
        self.vector = (
            _pack(full, [k for k in full.parts if self.placement[k] == mesh.rank])
            if self.tiled
            else self.local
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
        self.panel_spectra: dict[int, torch.Tensor] = {}
        self.retained_norm = 0.0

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
                part.copy_(
                    self.panel_spectra[m] if m in self.panel_spectra else next(source)
                )
        norm, loss, ranks = select_ranks(
            list(torch.split(self.mesh.sum(packed), self.widths)), cap, cutoff
        )
        self.retained_norm = norm**0.5
        self.bond = {m: k for m, k in zip(self.charges, ranks, strict=True) if k}
        return (
            norm,
            loss,
            [
                k
                for m, k in zip(self.charges, ranks, strict=True)
                if self.owner[m] == self.mesh.rank and m not in self.panel_spectra
            ],
        )

    def split(
        self,
        x: torch.Tensor,
        cap: int,
        cutoff: float,
        move_left: bool,
        counts: dict[str, int],
        *,
        driver: str = "gesvd",
    ) -> tuple[Site, Site, Bond, float]:
        panels = None
        jacobi: dict[int, u1_jacobi.Charge] = {}
        if (
            driver == "gram_eigh_fp64"
            and x.is_cuda
            and (cutoff or cap < self.full_rank)
        ):
            jacobi = u1_jacobi.project(self, x, move_left)
            helpers = u1_panels.plan(self, move_left) if self.tiled else {}
            if helpers:
                panels = u1_panels.Panels(self, helpers, move_left)
                if not panels.project(x):
                    self.mesh.panel_retries += 1
                    panels = None
                else:
                    self.mesh.panel_charges += len(helpers)
        local = self.local
        excluded = set(jacobi)
        if panels is not None:
            self.panel_spectra.update(panels.spectra)
            excluded.update(panels.helpers)
        if self.tiled or excluded:
            full = self.full
            if excluded:
                full = _pack(
                    full, [k for k in full.parts if _middle(k) not in excluded]
                )
                local = _pack(
                    full,
                    [k for k in full.parts if self.owner[_middle(k)] == self.mesh.rank],
                )
            x = u1_tiles.regroup(
                self.mesh, full, self.vector, local, self.placement, self.owner, x
            )
        elements = local.size + sum(
            t.size(0) * j.cols for j in jacobi.values() for t in j.blocks.values()
        )
        if panels is not None:
            elements += sum(v.numel() for v in panels.projected.values())
        self.mesh.factor_peak = max(self.mesh.factor_peak, elements)
        partial: dict[str, int] = {}
        first, second, _, loss = local.split(
            x, cap, cutoff, move_left, counts=partial, group=self, driver=driver
        )
        method = next(iter(partial))
        if jacobi or (panels is not None and (panels.basis or panels.projected)):
            method = "u1_gram_eigh_fp64"
        counts[method] = counts.get(method, 0) + 1
        if panels is not None:
            panels.finish(self.bond, self.retained_norm, first, second)
        for m, solver in jacobi.items():
            solver.finish(self.bond.get(m, 0), self.retained_norm, first, second)
        self.panel_spectra = {}
        return first, second, self.bond, loss

    def solve(
        self,
        env: SweepStorage,
        i: int,
        perturb: torch.Generator | None,
        iterations: int,
        dim: int | None,
        tolerance: float,
    ) -> RitzPair:
        theta = env.join(i, self.vector, self.placement)
        if perturb is not None:
            noise = torch.empty_like(theta).normal_(generator=perturb)
            noise.div_(self.mesh.sum(noise.norm().square()).sqrt())
            theta.add_(noise, alpha=0.01)
            del noise
        action: Exchange | u1_stream.StreamAction
        if self.full.size * theta.element_size() > u1_stream._WINDOW_BYTES:
            env.offload_pair(i)
            action = u1_stream.StreamAction(self, env, i)
        else:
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

    def __init__(self, shard: Shard, env: SweepStorage, i: int):
        self.mesh = mesh = shard.mesh
        left, right, targets, routes = env.bind(i, shard.full, shard.placement)
        self.exchange = bool(routes)
        self.saved = shard.saved
        self.units = 2 if mesh.like.is_complex() else 1
        self.send: list[slice] = []
        ghosts: list[Pair] = []
        self.inputs: list[int] = []
        self.outputs: list[int] = []
        for peer in range(mesh.size):
            outgoing = [shard.vector.parts[k] for k in sorted(routes[mesh.rank, peer])]
            self.send.extend(outgoing)
            self.inputs.append(sum(self.units * (s.stop - s.start) for s in outgoing))
            incoming = sorted(routes[peer, mesh.rank])
            ghosts.extend(incoming)
            self.outputs.append(
                sum(
                    self.units * (shard.full.parts[k].stop - shard.full.parts[k].start)
                    for k in incoming
                )
            )
        self.ghosts = _pack(shard.full, ghosts)
        self.apply = FactoredAction(
            shard.vector,
            targets,
            [x for (ch, _), x in left.items() if ch == "start"],
            [x for (ch, _), x in right.items() if ch == "done"],
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.mesh.halo_saved += self.saved
        if not self.exchange:
            return self.apply(x)
        send = torch.cat([x[s] for s in self.send]) if self.send else x.new_empty(0)
        recv = x.new_empty(sum(self.outputs) // self.units)
        dist.all_to_all_single(
            torch.view_as_real(recv).flatten() if self.units == 2 else recv,
            torch.view_as_real(send).flatten() if self.units == 2 else send,
            self.outputs,
            self.inputs,
            group=self.mesh.group,
        )
        self.mesh.sent += send.numel() * send.element_size()
        self.mesh.received += recv.numel() * recv.element_size()
        self.mesh.calls += 1
        del send
        return self.apply(x, {k: self.ghosts.view(recv, k) for k in self.ghosts.parts})
