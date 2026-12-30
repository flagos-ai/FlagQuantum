"""Distributed block Jacobi diagonalization of a charge's left Gram matrix."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .factorization import _is_linalg_error
from .u1 import Site
from .u1_routes import route

if TYPE_CHECKING:
    from .u1_sharded import Mesh, Shard

_MAX_SWEEPS = 24
_TOL = 1e-13
_LOCAL_LIMIT = 24576


def schedule(size: int) -> list[list[tuple[int, int]]]:
    """Round-robin disjoint pairs, with a fixed first stripe."""
    ring = list(range(2 * size))
    rounds: list[list[tuple[int, int]]] = []
    for _ in range(2 * size - 1):
        pairs = []
        for i in range(size):
            a, b = ring[i], ring[-1 - i]
            pairs.append((min(a, b), max(a, b)))
        # Adjacent slots in successive ring rounds share one stripe.
        # Alternate their owners, leaving the last odd slot in place.
        # The final round returns to the original slot order.
        if len(rounds) % 2:
            for slot in range(0, size - 1, 2):
                pairs[slot], pairs[slot + 1] = pairs[slot + 1], pairs[slot]
        rounds.append(pairs)
        ring = [ring[0], ring[-1], *ring[1:-1]]
    return rounds


class Jacobi:
    """Hold two row stripes of [Qᴴ A, Qᴴ] on each rank."""

    def __init__(self, mesh: Mesh, rows: int, cols: int):
        self.mesh = mesh
        self.rows = rows
        self.cols = cols
        count = 2 * mesh.size
        if rows < count or cols < 1:
            raise ValueError("Expected at least two Jacobi stripes per rank.")
        self.offsets = [i * rows // count for i in range(count + 1)]
        self.heights = [self.offsets[i + 1] - self.offsets[i] for i in range(count)]
        self.rounds = schedule(mesh.size)
        self.home = {k: rank for rank, pair in enumerate(self.rounds[0]) for k in pair}
        self.blocks: dict[int, torch.Tensor] = {}
        self.sweeps = 0
        self.pivot = 0
        self.residual = 0.0

    def _exchange(self, old: list[tuple[int, int]], new: list[tuple[int, int]]) -> None:
        owners = {k: r for r, pair in enumerate(old) for k in pair}
        readers = {k: {r} for r, pair in enumerate(new) for k in pair}
        shapes = {k: (h, self.rows + self.cols) for k, h in enumerate(self.heights)}
        self.blocks = route(self.mesh, self.blocks, shapes, owners, readers, "jacobi")

    def _rotate(
        self, pair: tuple[int, int], threshold: float, verify: bool, first: bool
    ) -> tuple[bool, float]:
        a, b = pair
        if verify and not first:
            # The first round already counted both diagonal blocks.
            cross = self.blocks[a][:, : self.cols] @ self.blocks[b][:, : self.cols].mH
            return False, math.sqrt(2.0) * float(cross.norm())
        data = torch.cat([self.blocks[a], self.blocks[b]])
        self.pivot = max(self.pivot, data.size(0))
        projected = data[:, : self.cols]
        gram = projected @ projected.mH
        error = 0.0
        if threshold >= 0:
            diagonal = gram.diagonal().clone()
            gram.diagonal().zero_()
            error = float(gram.norm())
            if verify or error <= threshold:
                return False, error
            gram.diagonal().copy_(diagonal)
        self.blocks.clear()
        rotation = torch.linalg.eigh(gram)[1]
        rotated = rotation.mH @ data
        self.blocks[a], self.blocks[b] = torch.split(
            rotated, [self.heights[a], self.heights[b]]
        )
        return True, error

    def solve(self, local: dict[int, torch.Tensor]) -> torch.Tensor:
        """Return globally ordered projected norms after a rotation-free pass."""
        mesh = self.mesh
        scale = mesh.like.real.new_zeros(())
        self.blocks.clear()
        for k in self.rounds[0][mesh.rank]:
            panel = local[k]
            scale.add_(panel.norm().square())
            data = panel.new_zeros((self.heights[k], self.cols + self.rows))
            data[:, : self.cols].copy_(panel)
            data[:, self.cols + self.offsets[k] :].diagonal().fill_(1)
            self.blocks[k] = data
        del data, panel, local
        squared_norm = float(mesh.sum(scale))
        threshold = squared_norm * _TOL / len(self.heights)
        if not math.isfinite(threshold):
            raise ValueError("Non-finite distributed Jacobi input.")
        verify = False
        for sweep in range(_MAX_SWEEPS):
            changed = False
            accumulated = 0.0
            for j, pairs in enumerate(self.rounds):
                failed = False
                try:
                    rotated, error = self._rotate(
                        pairs[mesh.rank], threshold if sweep else -1.0, verify, j == 0
                    )
                    changed |= rotated
                    if squared_norm:
                        accumulated += (error / squared_norm) ** 2
                except RuntimeError as exc:
                    if not _is_linalg_error(exc):
                        raise
                    failed = True
                if mesh.sum(
                    mesh.like.new_tensor(int(failed), dtype=torch.int64)
                ).item():
                    raise RuntimeError("Distributed Jacobi pivot eigensolve failed.")
                self._exchange(pairs, self.rounds[(j + 1) % len(self.rounds)])
            self.sweeps = sweep + 1
            stats = mesh.sum(mesh.like.real.new_tensor([float(changed), accumulated]))
            rotations, error_squared = stats.tolist()
            residual = math.sqrt(error_squared)
            if not rotations and residual <= _TOL:
                self.residual = residual
                break
            # A few pairs may exceed their equal share even when the full
            # off-diagonal norm meets tolerance. Verify without rotations
            # before accepting. A failed check resumes ordinary sweeps.
            verify = bool(rotations and sweep and residual <= 2 * _TOL)
        else:
            raise RuntimeError("Distributed Jacobi did not converge.")
        values = mesh.like.real.new_zeros(self.rows)
        for k, data in self.blocks.items():
            values[self.offsets[k] : self.offsets[k + 1]] = torch.linalg.vector_norm(
                data[:, : self.cols], dim=1
            )
        spectrum, self.order = torch.sort(
            mesh.sum(values), descending=True, stable=True
        )
        return spectrum[: min(self.rows, self.cols)]


class Charge(Jacobi):
    """Route one charge directly between Krylov tiles and Jacobi stripes."""

    def __init__(self, shard: Shard, m: int, reverse: bool):
        full = shard.full
        lhs = [full.left.get(m - p, 0) for p in (0, 1)]
        rhs = [full.right.get(m + r, 0) for r in (0, 1)]
        self.row_sizes, self.col_sizes = (rhs, lhs) if reverse else (lhs, rhs)
        super().__init__(shard.mesh, sum(self.row_sizes), sum(self.col_sizes))
        self.reverse = reverse
        self.m = m
        self.owner = shard.owner[m]

    def input(self, shard: Shard, x: torch.Tensor) -> dict[int, torch.Tensor]:
        shapes = {}
        sources = {}
        readers = {}
        local = {}
        destinations = {}
        for k, rank in self.home.items():
            start, end = self.offsets[k : k + 2]
            for i, height in enumerate(self.row_sizes):
                top = sum(self.row_sizes[:i])
                lo = max(top, start)
                hi = min(top + height, end)
                if hi <= lo:
                    continue
                for j, width in enumerate(self.col_sizes):
                    if not width:
                        continue
                    p, r = (j, i) if self.reverse else (i, j)
                    key = (self.m - p, p, r)
                    piece = (k, i, j)
                    shapes[piece] = (hi - lo, width)
                    sources[piece] = shard.placement[key]
                    readers[piece] = {rank}
                    destinations[piece] = (lo - start, sum(self.col_sizes[:j]))
                    if sources[piece] == self.mesh.rank:
                        view = shard.vector.view(x, key)
                        local[piece] = (view.T if self.reverse else view)[
                            lo - top : hi - top
                        ]
        pieces = route(self.mesh, local, shapes, sources, readers, "jacobi_input")
        result = {
            k: x.new_empty((self.heights[k], self.cols))
            for k in self.rounds[0][self.mesh.rank]
        }
        for piece, t in pieces.items():
            row, col = destinations[piece]
            result[piece[0]][row : row + t.size(0), col : col + t.size(1)].copy_(t)
        return result

    def finish(self, rank: int, norm: float, first: Site, second: Site) -> None:
        """Stream selected vectors to their owner one stripe at a time."""
        mesh = self.mesh
        if not rank:
            self.blocks.clear()
            return
        a, b = (
            (self.col_sizes, self.row_sizes)
            if self.reverse
            else (self.row_sizes, self.col_sizes)
        )
        if mesh.rank == self.owner:
            for bit in (0, 1):
                if a[bit]:
                    first[self.m - bit, bit] = mesh.like.new_empty((a[bit], rank))
                if b[bit]:
                    second[self.m, bit] = mesh.like.new_empty((rank, b[bit]))
        selected = self.order[:rank]
        for k, src in self.home.items():
            lo, hi = self.offsets[k : k + 2]
            positions = torch.where((selected >= lo) & (selected < hi))[0]
            data = self.blocks.pop(k, None)
            if not positions.numel():
                continue
            local = {}
            if data is not None:
                local[k] = data.index_select(0, selected[positions] - lo)
            del data
            received = route(
                mesh,
                local,
                {k: (positions.numel(), self.cols + self.rows)},
                {k: src},
                {k: {self.owner}},
                "jacobi_factor",
            )
            if mesh.rank == self.owner:
                values = received[k]
                basis = values[:, self.cols :].mH
                center = values[:, : self.cols].div_(norm)
                left, right = (center.T, basis.T) if self.reverse else (basis, center)
                for bit, t in enumerate(torch.split(left, a, dim=0)):
                    if t.numel():
                        first[self.m - bit, bit].index_copy_(1, positions, t)
                for bit, t in enumerate(torch.split(right, b, dim=1)):
                    if t.numel():
                        second[self.m, bit].index_copy_(0, positions, t)
                del values, basis, center, left, right, t
            del received, local


def project(shard: Shard, x: torch.Tensor, reverse: bool) -> dict[int, Charge]:
    """Diagonalize oversized charges before the shared truncation decision."""
    mesh = shard.mesh
    result = {}
    for m in shard.charges:
        full = shard.full
        a = sum(full.left.get(m - p, 0) for p in (0, 1))
        b = sum(full.right.get(m + r, 0) for r in (0, 1))
        rows, cols = (b, a) if reverse else (a, b)
        if max(rows, cols) <= _LOCAL_LIMIT or min(rows, cols) < max(2 * mesh.size, 128):
            continue
        solver = Charge(shard, m, reverse)
        singular = solver.solve(solver.input(shard, x))
        result[m] = solver
        if solver.owner == mesh.rank:
            shard.panel_spectra[m] = singular
        mesh.jacobi_residual = max(mesh.jacobi_residual, solver.residual)
        mesh.jacobi_charges += 1
        mesh.jacobi_sweeps += solver.sweeps
        mesh.jacobi_pivot = max(mesh.jacobi_pivot, solver.pivot)
    return result
