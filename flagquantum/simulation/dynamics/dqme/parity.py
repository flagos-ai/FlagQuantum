"""Exact multi-orbital hierarchy evolution by fermionic occupation parity."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .evolution import Problem
    from .generator import Generator
    from .shard import Partition


def preserves_parity(p: Problem) -> bool:
    """Require exact structural zeros, including in the initial density."""
    d = p.initial.size(-1)
    if (
        not p.fermionic
        or d < 2
        or d & (d - 1)
        or p.initial.shape != (d, d)
        or p.initial_blocks is not None
        or p.require_gradients
        or p.drives
        or p.collapse
        or p.rk_tolerance is not None
    ):
        return False
    # Register bit order does not affect the parity of a basis index.
    bits = torch.tensor([i.bit_count() % 2 for i in range(d)], device=p.initial.device)
    cross = bits[:, None] != bits[None, :]
    operators = (p.initial, p.hamiltonian, *p.couplings)
    checks = []
    for op, odd in zip(operators, (False, False, *p.fermionic), strict=True):
        if not isinstance(op, torch.Tensor) or op.shape != (d, d) or op.requires_grad:
            return False
        # Never threshold a weak parity-breaking matrix element.
        checks.append(((op == 0) | (cross == odd)).all())
    return not any(v.requires_grad for v in p.coefficients) and bool(
        torch.stack(checks).all()
    )


def _order(d: int, device: torch.device) -> torch.Tensor:
    return torch.tensor(
        sorted(range(d), key=lambda i: i.bit_count() % 2), device=device
    )


def pack_operator(matrix: torch.Tensor, odd: bool = False) -> torch.Tensor:
    """Group the two allowed square sectors by output row parity."""
    d = matrix.size(0)
    if d == 2:
        return (matrix.flip(1) if odd else matrix).diagonal().contiguous()
    order = _order(d, matrix.device)
    blocks = (
        matrix.index_select(0, order)
        .index_select(1, order)
        .reshape(2, d // 2, 2, d // 2)
    )
    return torch.stack((blocks[0, :, int(odd)], blocks[1, :, int(not odd)])).flatten()


def unpack_blocks(
    state: torch.Tensor, bits: torch.Tensor | None = None
) -> torch.Tensor:
    """Restore physical register order. Physical readout always has even parity."""
    k = math.isqrt(state.size(-1) // 2)
    if k == 1:
        diag = torch.diag_embed(state)
        return (
            diag
            if bits is None
            else torch.where(bits[:, None, None], diag.flip(-1), diag)
        )
    # Scatter straight into the public order. Only the final checkpoint
    # needs a per-block index, and no second dense hierarchy is materialized.
    d = 2 * k
    order = _order(d, state.device).reshape(2, k)
    rows = d * order[:, :, None]
    same = (rows + order[:, None, :]).flatten()
    indices = same.expand(len(state), -1)
    if bits is not None:
        opposite = (rows + order.flip(0)[:, None, :]).flatten()
        indices = torch.where(bits[:, None], opposite, same)
    result = state.new_zeros(len(state), d * d)
    return result.scatter_(1, indices, state).view(-1, d, d)


def _products(
    state: torch.Tensor, bits: torch.Tensor, op: torch.Tensor, odd: bool, fused: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """For row sector s and auxiliary parity b, the column sector is s XOR b."""
    k = math.isqrt(op.numel() // 2)
    if fused and k <= 8 and state.numel() < 2**30:
        from ...kernels.triton.numerics.dqme import sector_products

        return sector_products(state, bits, op, k, odd)
    blocks = state.reshape(-1, 2, k, k)
    matrix = op.reshape(2, k, k)
    left = matrix @ (blocks.flip(1) if odd else blocks)
    # Select the right operand by the source column, without copying the
    # operator once per row of the hierarchy.
    right = torch.where(
        bits[:, None, None, None], blocks @ matrix.flip(0), blocks @ matrix
    )
    return left.flatten(1), right.flatten(1)


@dataclass(frozen=True)
class ParityLayout:
    bits: torch.Tensor

    @classmethod
    def tiers(cls, p: Problem) -> ParityLayout:
        """Match the tier, binary degree and bosonic multiset order of graded edges."""
        f = p.fermion_modes
        b = sum(p.mode_counts) - f
        runs = []
        for depth in range(p.max_tier + 1 if b else min(f, p.max_tier) + 1):
            for k in range(0 if b else depth, min(depth, f) + 1):
                count = math.comb(f, k) * (
                    math.comb(b + depth - k - 1, depth - k) if b else 1
                )
                runs.append(torch.full((count,), bool(k % 2), device="cpu"))
        return cls(torch.cat(runs).to(p.initial.device))

    @classmethod
    def build(cls, p: Problem, part: Partition) -> ParityLayout:
        """Infer parity from local links without enumerating remote occupations."""
        n = part.size
        if not n:
            return cls(torch.empty(0, dtype=torch.bool, device=p.initial.device))
        groups = list(zip(p.fermionic, part.domain.edges, strict=True))
        # Each occupied binary digit contributes exactly one lower link.
        children = torch.cat([edges[:, 1] for odd, edges in groups if odd])
        parity = torch.bincount(children[children < n], minlength=n) % 2
        remote = parity.new_zeros(part.domain.total - n)
        for odd, edges in groups:
            for source, target in ((0, 1), (1, 0)):
                cross = edges[:, source] >= n
                owned = edges[cross, target]
                outside = edges[cross, source] - n
                # All local neighbors agree on each remote row's parity.
                remote.index_fill_(0, outside[parity[owned] != int(odd)], 1)

        return cls(torch.cat((parity, remote)).bool().to(p.initial.device))

    def unpack(self, state: torch.Tensor) -> torch.Tensor:
        """Restore a checkpoint in the public density-matrix representation."""
        return unpack_blocks(state, self.bits)


Reduction = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _compact_sources(
    sources: torch.Tensor, owned: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep local indices and remap only this term's referenced halo rows."""
    remote = sources >= owned
    rows, inverse = torch.unique(sources[remote], sorted=True, return_inverse=True)
    mapped = sources.clone()
    mapped[remote] = owned + inverse
    return mapped, rows - owned


class ParityAction:
    """Store exactly the two allowed matrix sectors in every hierarchy block."""

    def __init__(self, gen: Generator, layout: ParityLayout):
        self.layout = layout
        owned = gen.domain.owned if gen.domain is not None else len(gen.decay)
        assert isinstance(gen.h, torch.Tensor)
        self.fused = bool(gen.graded and gen.graded[0].csr is not None)
        self.h = pack_operator(gen.h)
        self.free = -gen.decay[:owned, None]
        if self.h.numel() == 2:
            energy = -1j * (self.h - self.h.flip(0))
            self.free = self.free + layout.bits[:owned, None] * energy
        self.terms: list[tuple[bool, torch.Tensor, torch.Tensor, Reduction]] = []
        self.halos: list[torch.Tensor] = []
        split = (
            self.fused
            and owned < len(layout.bits)
            and 2 < self.h.numel() <= 128
            and len(layout.bits) * self.h.numel() < 2**30
            and all(t.csr is not None for t in gen.graded)
        )
        for term in gen.graded:
            op = term.operator
            assert isinstance(op, torch.Tensor)
            # Left multiplication flips the source row for an odd operator.
            # The right factor is selected by the source column instead.
            left = pack_operator(op, term.odd)
            right = (
                torch.where(layout.bits[:, None], left.flip(0), left)
                if self.h.numel() == 2
                else left
            )
            reduce: Reduction = term.reduce
            if term.csr is not None:
                # Retain only sorted links, not the original edge tables.
                from ...kernels.triton.numerics.dqme import accumulate

                offsets, sources, weights, rows = term.csr
                if split:
                    sources, halo = _compact_sources(sources, owned)
                    self.halos.append(halo)
                reduce = partial(
                    accumulate,
                    offsets=offsets,
                    sources=sources,
                    weights=weights,
                    rows=rows,
                )
            self.terms.append((term.odd, left, right, reduce))

    def __call__(self, state: torch.Tensor) -> torch.Tensor:
        return self.local_derivative(state)

    def local_derivative(
        self, owned: torch.Tensor, finish: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor:
        if self.h.numel() > 2:
            a, b = _products(
                owned, self.layout.bits[: len(owned)], self.h, False, self.fused
            )
            out = torch.addcmul(-1j * (a - b), owned, self.free).unsqueeze(1)
        else:
            out = (owned * self.free).unsqueeze(1)
        if self.halos:
            assert finish is not None
            return self._overlap(owned, out, finish)
        full = owned if finish is None else torch.cat((owned, finish()))
        flipped = full.flip(1) if self.h.numel() == 2 else None
        for odd, left, right, reduce in self.terms:
            if flipped is None:
                lhs, rhs = _products(full, self.layout.bits, left, odd, self.fused)
            else:
                lhs = (flipped if odd else full) * left
                rhs = full * right
            out = reduce(out, lhs.unsqueeze(1), rhs.unsqueeze(1))
        return out.squeeze(1)

    def _overlap(
        self, owned: torch.Tensor, out: torch.Tensor, finish: Callable[[], torch.Tensor]
    ) -> torch.Tensor:
        """Project owned rows during exchange, then fill only required halo slots."""
        from ...kernels.triton.numerics.dqme import write_sector_products

        n, width = owned.shape
        k = math.isqrt(width // 2)
        halo = None
        # Limit live product pairs even with many reservoirs. Only the first
        # group can overlap communication. Later groups reuse its storage.
        for start in range(0, len(self.terms), 4):
            terms = self.terms[start : start + 4]
            indices = self.halos[start : start + 4]
            buffers = []
            for (odd, op, _, _), rows in zip(terms, indices, strict=True):
                left = owned.new_empty(n + len(rows), width)
                right = torch.empty_like(left)
                write_sector_products(
                    owned, self.layout.bits, op, k, odd, left[:n], right[:n]
                )
                buffers.append((left, right))

            if halo is None:
                halo = finish()
            for (odd, op, _, reduce), rows, (left, right) in zip(
                terms, indices, buffers, strict=True
            ):
                write_sector_products(
                    halo, self.layout.bits[n:], op, k, odd, left[n:], right[n:], rows
                )
                out = reduce(out, left.unsqueeze(1), right.unsqueeze(1))
        return out.squeeze(1)


def rk_interval(
    derivative: Callable[[torch.Tensor], torch.Tensor],
    state: torch.Tensor,
    interval: torch.Tensor,
) -> torch.Tensor:
    """Fuse stage arithmetic without reordering the four halo dependencies."""
    from ...kernels.triton.numerics.dqme import rk_update
    from ..integrators import SUBSTEPS_PER_INTERVAL

    dt = (interval / SUBSTEPS_PER_INTERVAL).to(state.real.dtype)
    for _ in range(SUBSTEPS_PER_INTERVAL):
        # The generator returns a fresh slope, so k1 doubles as the RK sum.
        partial = derivative(state)
        current = rk_update(state, partial, dt, partial, 1)
        for stage in (2, 3, 4):
            current = rk_update(state, derivative(current), dt, partial, stage)
        state = current
    return state
