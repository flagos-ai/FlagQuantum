"""Tensor sampling for certified directed strata on one accelerator."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.qec._surgery.five import _Five
from flagquantum.qec._surgery.four import _Four
from flagquantum.qec._surgery.four_bound import _Support


def _cdf(weights: NDArray[np.float64]) -> NDArray[np.float64]:
    cumulative = weights.cumsum(axis=-1)
    total = cumulative[..., -1:]
    # Unreachable automaton states have zero completion mass.
    return cumulative / np.where(total > 0, total, 1.0)


def _select(cdf: torch.Tensor, rows: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Binary search one conditional CDF per draw without expanding the table."""
    low = torch.zeros_like(rows)
    high = torch.full_like(rows, cdf.shape[1] - 1)
    for _ in range((cdf.shape[1] - 1).bit_length()):
        mid = (low + high) // 2
        advance = cdf[rows, mid] <= u
        low = torch.where(advance, mid + 1, low)
        high = torch.where(advance, high, mid)
    return low


class _DeviceSampler:
    """Keep proposals, rejection masks and packed effects on the same device."""

    def __init__(
        self,
        four: _Four,
        five: _Five | None,
        effects: NDArray[np.uint8],
        device: torch.device,
    ):
        self.device = device
        self.generator = torch.Generator(device=device)
        self.records = 0

        def upload(array):
            return torch.as_tensor(array, device=device)

        self.effects = upload(effects)
        self.ids = upload(four.ids)
        self.first = upload(four.first)
        self.steps = upload(four.steps)
        self.after = upload(four.after)
        self.acceptance = four.acceptance
        self.pairs = None
        if four.support is not None:
            if not isinstance(four.support, _Support):
                raise ValueError("device sampling does not support anchor proposals")
            self.pairs = upload(four.support.pairs)
        self.blocks = upload(_cdf(np.array([b[3] for b in four.blocks])))
        self.stops = upload(np.array([b[2] for b in four.blocks]))
        width = max(len(b[0]) for b in four.blocks)
        probs = np.ones((len(four.blocks), width))
        indices = np.zeros(probs.shape, dtype=np.int64)
        for i, (ids, weights, _, _) in enumerate(four.blocks):
            indices[i, : len(ids)] = ids
            probs[i, : len(ids)] = _cdf(weights)
        self.indices = upload(indices)
        self.probs = upload(probs)
        eight = four.eight
        self.split = eight is not None
        if eight is not None:
            if eight.residual is not None:
                raise ValueError("device sampling does not support bound_eight")
            self.table = upload(eight.table)
            self.rank = upload(eight.rank)
            self.threshold = eight.n
            self.next_edge = [
                upload(_cdf(suffix[eight.table] * eight.totals))
                for suffix in reversed(eight.suffixes)
            ]
            self.valid = upload(eight.valid)
            self.offsets = upload(eight.offsets)
            self.mechanisms = upload(eight.mechanism_cdf)
            self.depth = (int(np.diff(eight.offsets).max()) - 1).bit_length()
        if five is not None:
            self.mix = upload(_cdf(five.mix))
            self.visible = upload(five.visible)
            self.visible_cdf = upload(_cdf(five.visible_p))
            self.hidden = upload(five.hidden)
            if len(five.hidden):
                self.hidden_cdf = upload(_cdf(five.hidden_p))
            self.five_acceptance = five.acceptance

    def _uniform(self, *size: int) -> torch.Tensor:
        return torch.rand(
            size, generator=self.generator, dtype=torch.float64, device=self.device
        )

    def _terminal(self, edges: torch.Tensor) -> torch.Tensor:
        ordered = edges.gather(1, self.rank[edges].argsort(dim=1))
        state = torch.zeros_like(edges[:, 0])
        for edge in ordered.T:
            state = self.table[state, edge]
        return state

    def _eight(self, n: int) -> torch.Tensor:
        state = torch.zeros(n, device=self.device, dtype=torch.long)
        columns = []
        for cdf in self.next_edge:
            edge = _select(cdf, state, self._uniform(n))
            columns.append(edge)
            state = self.table[state, edge]
        edges = torch.stack(columns, dim=1)
        low, high = self.offsets[edges], self.offsets[edges + 1] - 1
        u = self._uniform(n, 4)
        for _ in range(self.depth):
            mid = (low + high) // 2
            advance = self.mechanisms[mid] <= u
            low = torch.where(advance, mid + 1, low)
            high = torch.where(advance, high, mid)
        return self.valid[low]

    def _four_candidates(self, n: int) -> torch.Tensor:
        block = torch.searchsorted(self.blocks, self._uniform(n), right=True)
        rows = block[:, None]
        ids = self.indices[
            rows, _select(self.probs, rows.expand(-1, 4), self._uniform(n, 4))
        ]
        edges = self.ids[ids]
        first = self.first[edges]
        keep = first.amin(1) < self.stops[block]
        keep &= edges.sort(1).values.diff(dim=1).ne(0).all(1)
        if self.pairs is not None:
            order = (first * len(self.first) + edges).argsort(dim=1)
            path = edges.gather(1, order)
            repeated = self.first[path[:, 0]] == self.first[path[:, 1]]
            keep &= repeated | self.pairs[path[:, :-1], path[:, 1:]].all(1)
        path = edges.gather(1, self.steps[edges].argsort(dim=1))
        keep &= ~self.after[path[:, :-1], path[:, 1:]].all(1)
        if self.split:
            keep &= self._terminal(edges) < self.threshold
        return ids[keep]

    def _candidates(self, size: int, order: int) -> torch.Tensor:
        if order == 4:
            return self._four_candidates(size)
        ids = self.visible[
            torch.searchsorted(self.visible_cdf, self._uniform(size, 5), right=True)
        ]
        edges = self.ids[ids]
        distinct = edges.sort(1).values.diff(dim=1).ne(0).all(1)
        return ids[distinct & (self._terminal(edges) < 0)]

    def _residual(self, n: int, order: int) -> torch.Tensor:
        acceptance = self.acceptance if order == 4 else self.five_acceptance
        chunks = []
        remaining = n
        while remaining:
            size = min(4 * n, max(16, int(remaining * 1.1 / acceptance)))
            accepted = self._candidates(size, order)
            chunks.append(accepted[:remaining])
            remaining -= len(chunks[-1])
        return torch.cat(chunks)

    @staticmethod
    def _groups(kind: torch.Tensor) -> Iterator[torch.Tensor]:
        for k in range(3):
            yield torch.nonzero(kind == k).flatten()

    def draw(self, n: int, order: int, subgroup: int) -> torch.Tensor:
        if order == 4:
            return self._eight(n) if subgroup == 3 else self._residual(n, 4)
        kind = torch.searchsorted(self.mix, self._uniform(n), right=True)
        ids = torch.empty((n, 5), device=self.device, dtype=torch.long)
        for k, rows in enumerate(self._groups(kind)):
            count = len(rows)
            if not count:
                continue
            if k == 0:
                ids[rows] = self._residual(count, 5)
            else:
                ids[rows, :4] = (
                    self._residual(count, 4) if k == 1 else self._eight(count)
                )
                ids[rows, 4] = self.hidden[
                    torch.searchsorted(
                        self.hidden_cdf, self._uniform(count), right=True
                    )
                ]
        return ids

    def batches(
        self, shots: int, batch: int, seed: int, key: tuple[int, ...]
    ) -> Iterator[torch.Tensor]:
        stream = np.random.SeedSequence(seed, spawn_key=(0, 2, len(key), *key))
        self.generator.manual_seed(int(stream.generate_state(1, dtype=np.uint64)[0]))
        for start in range(0, shots, batch):
            ids = self.draw(min(batch, shots - start), key[0], key[-1])
            packed = self.effects.index_select(0, ids[:, 0])
            for column in ids.T[1:]:
                packed.bitwise_xor_(self.effects.index_select(0, column))
            self.records += len(ids)
            yield packed
