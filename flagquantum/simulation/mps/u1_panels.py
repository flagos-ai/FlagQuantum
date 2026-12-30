"""Split a wide charge matrix by physical columns for projected SVD."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import u1_jacobi
from .factorization import _is_linalg_error
from .u1 import Bond, Pair, Site
from .u1_routes import route

if TYPE_CHECKING:
    from .u1_sharded import Shard


def plan(shard: Shard, reverse: bool) -> dict[int, int]:
    """Assign at most one panel per rank, keeping the first on its owner."""
    full = shard.full
    candidates = []
    for m in shard.charges:
        left = [full.left.get(m - p, 0) for p in (0, 1)]
        right = [full.right.get(m + r, 0) for r in (0, 1)]
        rows, cols = (right, left) if reverse else (left, right)
        if 128 <= sum(rows) <= sum(cols) <= u1_jacobi._LOCAL_LIMIT and min(cols) > 0:
            candidates.append((sum(rows) * sum(cols), m))
    helpers = {}
    busy: set[int] = set()
    # Reserve the largest eigensolve owners first. Choose a helper with the
    # smallest remaining whole-charge workload.
    loads = [0] * shard.mesh.size
    for key, part in full.parts.items():
        loads[shard.owner[key[0] + key[1]]] += part.stop - part.start
    for _, m in sorted(candidates, reverse=True):
        owner = shard.owner[m]
        if owner in busy or len(busy) == shard.mesh.size:
            continue
        free = [
            rank
            for rank in range(shard.mesh.size)
            if rank != owner and rank not in busy
        ]
        if not free:
            break
        helper = min(free, key=lambda rank: loads[rank])
        helpers[m] = helper
        busy.update((owner, helper))
    return helpers


class Panels:
    """One owner and one helper jointly project each selected charge."""

    def __init__(self, shard: Shard, helpers: dict[int, int], reverse: bool):
        self.shard = shard
        self.reverse = reverse
        self.helpers = helpers
        self.owners = {m: shard.owner[m] for m in helpers}
        self.widths = {
            m: w
            for m, w in zip(shard.charges, shard.widths, strict=True)
            if m in helpers
        }
        self.basis: dict[int, torch.Tensor] = {}
        self.projected: dict[int, torch.Tensor] = {}
        self.order: dict[int, torch.Tensor] = {}
        self.spectra: dict[int, torch.Tensor] = {}

    def _input(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        s = self.shard
        full = s.full
        shapes = {}
        readers = {}
        groups: dict[int, list[Pair]] = {}
        for k in full.parts:
            q, p, r = k
            m = q + p
            if m not in self.helpers:
                continue
            bit = p if self.reverse else r
            rank = self.helpers[m] if bit else self.owners[m]
            shapes[k] = (full.left[q], full.right[m + r])
            readers[k] = {rank}
            if rank == s.mesh.rank:
                groups.setdefault(m, []).append(k)
        blocks = route(
            s.mesh,
            {k: s.vector.view(x, k) for k in s.vector.parts},
            shapes,
            s.placement,
            readers,
            "panel_input",
        )
        # Window iteration is in incoming-charge order, whereas the oriented
        # matrix stacks physical bits in ascending order.
        axis = 2 if self.reverse else 1
        return {
            m: torch.cat(
                [
                    blocks[k].T if self.reverse else blocks[k]
                    for k in sorted(keys, key=lambda k: k[axis])
                ]
            )
            for m, keys in groups.items()
        }

    def _eigh(self, panels: dict[int, torch.Tensor]) -> bool:
        mesh = self.shard.mesh
        squares = {m: (w, w) for m, w in self.widths.items()}
        gram = {m: a @ a.mH for m, a in panels.items()}
        remote = route(
            mesh,
            gram,
            squares,
            self.helpers,
            {m: {r} for m, r in self.owners.items()},
            "panel_gram",
        )
        failed = False
        for m, other in remote.items():
            try:
                self.basis[m] = torch.linalg.eigh(gram[m].add_(other))[1]
            except RuntimeError as exc:
                if not _is_linalg_error(exc):
                    raise
                failed = True
        del gram, remote
        # All participants must take the same fallback before exchanging bases.
        if mesh.sum(mesh.like.new_tensor(int(failed), dtype=torch.int64)).item():
            return False
        received = route(
            mesh,
            self.basis,
            squares,
            self.owners,
            {m: {r} for m, r in self.helpers.items()},
            "panel_basis",
        )
        for m, a in panels.items():
            basis = self.basis[m] if m in self.basis else received[m]
            self.projected[m] = basis.mH @ a
        return True

    def project(self, x: torch.Tensor) -> bool:
        mesh = self.shard.mesh
        if not self._eigh(self._input(x)):
            return False
        widths = list(self.widths.values())
        weights = mesh.like.real.new_zeros(sum(widths))
        for m, part in zip(self.widths, torch.split(weights, widths), strict=True):
            if m in self.projected:
                part.copy_(torch.linalg.vector_norm(self.projected[m], dim=1).square())
        for m, total in zip(
            self.widths, torch.split(mesh.sum(weights), widths), strict=True
        ):
            if m in self.projected:
                values, order = torch.sort(total.sqrt(), descending=True, stable=True)
                self.order[m] = order
                if m in self.basis:
                    self.spectra[m] = values
        return True

    def finish(self, bond: Bond, norm: float, first: Site, second: Site) -> None:
        mesh = self.shard.mesh
        full = self.shard.full
        shapes = {
            m: (bond[m], full.left[m - 1] if self.reverse else full.right[m + 1])
            for m in self.helpers
            if m in bond
        }
        retained = {
            m: v.index_select(0, self.order[m][: bond[m]]).div_(norm)
            for m, v in self.projected.items()
            if m in bond
        }
        self.projected.clear()
        other = route(
            mesh,
            retained,
            shapes,
            self.helpers,
            {m: {r} for m, r in self.owners.items()},
            "panel_factor",
        )
        for m, right in other.items():
            basis = self.basis[m].index_select(1, self.order[m][: bond[m]])
            offset = 0
            for bit in (0, 1):
                width = (
                    full.right.get(m + bit, 0)
                    if self.reverse
                    else full.left.get(m - bit, 0)
                )
                if width:
                    piece = basis[offset : offset + width]
                    if self.reverse:
                        second[m, bit] = piece.T.contiguous()
                    else:
                        first[m - bit, bit] = piece.contiguous()
                    offset += width
                center = right if bit else retained[m]
                if self.reverse:
                    first[m - bit, bit] = center.T.contiguous()
                else:
                    second[m, bit] = center
