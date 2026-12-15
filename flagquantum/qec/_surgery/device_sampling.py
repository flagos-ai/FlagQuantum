"""Tensor sampling for certified directed strata on one accelerator."""

from __future__ import annotations

from collections.abc import Hashable, Iterator

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.qec._surgery.byte_cache import _ByteCache
from flagquantum.qec._surgery.five import _Five
from flagquantum.qec._surgery.four import _Four
from flagquantum.qec._surgery.four_bound import _Support
from flagquantum.qec._surgery.paths import _Count
from flagquantum.qec._surgery.six import _Six


def _six_ids(negative_suffix: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
    """Invert the conditional suffix CDFs in descending count order."""
    start = torch.zeros(uniforms.shape[1], device=uniforms.device, dtype=torch.long)
    columns = []
    for row, u in zip(negative_suffix, uniforms, strict=True):
        # Right search skips zero-probability plateaus, including byte padding.
        index = torch.searchsorted(row, (1 - u) * row[start], right=True) - 1
        columns.append(index)
        start = index + 1
    return torch.stack(columns, dim=1)


def _proposal_size(n: int, remaining: int, acceptance: float) -> int:
    """Bound a rejection round without changing the generator's draw shape."""
    return min(4 * n, max(16, int(remaining * 1.1 / acceptance)))


def _cdf(weights: NDArray[np.float64]) -> NDArray[np.float64]:
    cumulative = weights.cumsum(axis=-1)
    total = cumulative[..., -1:]
    # Unreachable automaton states have zero completion mass.
    return cumulative / np.where(total > 0, total, 1.0)


def _compact_cdf(
    weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int32]]:
    """Keep the first edge at each distinct positive cumulative probability."""
    # Normalize in the original order before dropping plateaus. This
    # preserves the exact thresholds used by right-sided binary search.
    cdf = _cdf(weights)
    keep = cdf > 0
    keep[:, 1:] &= cdf[:, 1:] > cdf[:, :-1]
    offsets = np.empty(len(cdf) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(keep.sum(axis=1), out=offsets[1:])
    return cdf[keep], offsets, np.nonzero(keep)[1].astype(np.int32)


def _select_edge(
    cdf: torch.Tensor,
    offsets: torch.Tensor,
    edges: torch.Tensor,
    state: torch.Tensor,
    u: torch.Tensor,
    depth: int,
) -> torch.Tensor:
    """Search only the reachable state's nonempty interval."""
    low, high = offsets[state], offsets[state + 1] - 1
    for _ in range(depth):
        mid = (low + high) // 2
        advance = cdf[mid] <= u
        low = torch.where(advance, mid + 1, low)
        high = torch.where(advance, high, mid)
    return edges[low].long()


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


class _SamplingTables:
    """Read-only partition data shared by Torch and Triton consumers."""

    def __init__(
        self,
        four: _Four,
        five: _Five | None,
        effects: NDArray[np.uint8],
        device: torch.device,
        six_rates: NDArray[np.float64] | None = None,
        six: _Six | None = None,
    ):
        self.device = device
        tensors = []

        def upload(array):
            # Complete each host copy before publishing to another stream.
            tensor = torch.from_numpy(np.ascontiguousarray(array)).to(
                device, non_blocking=False
            )
            tensors.append(tensor)
            return tensor

        self.effects = upload(effects)
        self.six = None
        self.six_mix = None
        self.hidden_pair = None
        if six is not None:
            self.six_mix = upload(_cdf(six.mix))
            self.six = upload(six.visible)
            if six.hidden is not None:
                self.hidden_pair = upload(six.hidden)
        elif six_rates is not None:
            self.six = upload(-np.stack(_Count(six_rates, 6).suffix[:0:-1]))
        self.ids = upload(four.ids)
        self.first = upload(four.first)
        self.steps = upload(four.steps)
        self.after = upload(four.after)
        self.acceptance = four.acceptance
        self.support_keys = None
        self.pairs = None
        if four.support is not None:
            if not isinstance(four.support, _Support):
                raise ValueError("device sampling does not support anchor proposals")
            self.pairs = upload(four.support.pairs)
            width = len(four.first)
            self.support_keys = upload(
                four.first * width + np.arange(width, dtype=np.int64)
            )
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
            transitions = [
                tuple(
                    upload(part)
                    for part in _compact_cdf(suffix[eight.table] * eight.totals)
                )
                for suffix in reversed(eight.suffixes)
            ]
            self.next_edge, self.edge_offsets, self.edge_ids = zip(
                *transitions, strict=True
            )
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

        self.tensors = tuple(tensors)
        self.size = sum(t.untyped_storage().nbytes() for t in self.tensors)


_sampling_tables = _ByteCache[_SamplingTables](limit=8, budget=128 * 1024**2)


class _DeviceSampler:
    """Own a private random stream and counters for one estimate."""

    def __init__(
        self,
        four: _Four,
        five: _Five | None,
        effects: NDArray[np.uint8],
        device: torch.device,
        *,
        partition_key: Hashable | None = None,
        six_rates: NDArray[np.float64] | None = None,
        six: _Six | None = None,
    ):
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.generator = torch.Generator(device=device)
        self.records = 0

        def build() -> _SamplingTables:
            return _SamplingTables(four, five, effects, device, six_rates, six)

        if device.type != "cuda" or partition_key is None:
            self.tables = build()
        else:
            self.tables = _sampling_tables.get(
                (partition_key, device, six_rates is not None, six is not None), build
            )
            # An eviction may release the last reference while a consumer's
            # kernels on another stream are still using these allocations.
            stream = torch.cuda.current_stream(device)
            for tensor in self.tables.tensors:
                tensor.record_stream(stream)

    def _uniform(self, *size: int) -> torch.Tensor:
        return torch.rand(
            size, generator=self.generator, dtype=torch.float64, device=self.device
        )

    def _terminal(self, edges: torch.Tensor) -> torch.Tensor:
        ordered = edges.gather(1, self.tables.rank[edges].argsort(dim=1))
        state = torch.zeros_like(edges[:, 0])
        for edge in ordered.T:
            state = self.tables.table[state, edge]
        return state

    def _eight(self, n: int) -> torch.Tensor:
        state = torch.zeros(n, device=self.device, dtype=torch.long)
        columns = []
        for cdf, offsets, ids in zip(
            self.tables.next_edge,
            self.tables.edge_offsets,
            self.tables.edge_ids,
            strict=True,
        ):
            edge = _select_edge(
                cdf,
                offsets,
                ids,
                state,
                self._uniform(n),
                (self.tables.table.shape[1] - 1).bit_length(),
            )
            columns.append(edge)
            state = self.tables.table[state, edge]
        edges = torch.stack(columns, dim=1)
        low, high = self.tables.offsets[edges], self.tables.offsets[edges + 1] - 1
        u = self._uniform(n, 4)
        for _ in range(self.tables.depth):
            mid = (low + high) // 2
            advance = self.tables.mechanisms[mid] <= u
            low = torch.where(advance, mid + 1, low)
            high = torch.where(advance, high, mid)
        return self.tables.valid[low]

    def _four_candidates(self, n: int) -> torch.Tensor:
        block = torch.searchsorted(self.tables.blocks, self._uniform(n), right=True)
        rows = block[:, None]
        ids = self.tables.indices[
            rows, _select(self.tables.probs, rows.expand(-1, 4), self._uniform(n, 4))
        ]
        edges = self.tables.ids[ids]
        first = self.tables.first[edges]
        keep = first.amin(1) < self.tables.stops[block]
        keep &= edges.sort(1).values.diff(dim=1).ne(0).all(1)
        if self.tables.pairs is not None:
            order = self.tables.support_keys[edges].argsort(dim=1)
            path = edges.gather(1, order)
            repeated = self.tables.first[path[:, 0]] == self.tables.first[path[:, 1]]
            keep &= repeated | self.tables.pairs[path[:, :-1], path[:, 1:]].all(1)
        path = edges.gather(1, self.tables.steps[edges].argsort(dim=1))
        keep &= ~self.tables.after[path[:, :-1], path[:, 1:]].all(1)
        if self.tables.split:
            keep &= self._terminal(edges) < self.tables.threshold
        return ids[keep]

    def _candidates(self, size: int, order: int) -> torch.Tensor:
        if order == 4:
            return self._four_candidates(size)
        ids = self.tables.visible[
            torch.searchsorted(
                self.tables.visible_cdf, self._uniform(size, 5), right=True
            )
        ]
        edges = self.tables.ids[ids]
        distinct = edges.sort(1).values.diff(dim=1).ne(0).all(1)
        return ids[distinct & (self._terminal(edges) < 0)]

    def _rejection_step(
        self, n: int, remaining: int, order: int, acceptance: float
    ) -> torch.Tensor:
        return self._candidates(_proposal_size(n, remaining, acceptance), order)

    def _residual(self, n: int, order: int) -> torch.Tensor:
        acceptance = (
            self.tables.acceptance if order == 4 else self.tables.five_acceptance
        )
        chunks = []
        remaining = n
        while remaining:
            accepted = self._rejection_step(n, remaining, order, acceptance)
            chunks.append(accepted[:remaining])
            remaining -= len(chunks[-1])
        return torch.cat(chunks)

    @staticmethod
    def _groups(kind: torch.Tensor) -> Iterator[torch.Tensor]:
        for k in range(3):
            yield torch.nonzero(kind == k).flatten()

    def _directed_six(self, n: int) -> torch.Tensor:
        t = self.tables
        assert t.six_mix is not None and t.six is not None
        kind = torch.searchsorted(t.six_mix, self._uniform(n), right=True)
        ids = torch.empty((n, 6), device=self.device, dtype=torch.long)
        for k in range(4):
            rows = torch.nonzero(kind == k).flatten()
            count = len(rows)
            if not count:
                continue
            if k == 0:
                ids[rows] = t.visible[_six_ids(t.six, self._uniform(6, count))]
            elif k == 1:
                ids[rows, :5] = self._residual(count, 5)
                ids[rows, 5] = t.hidden[
                    torch.searchsorted(t.hidden_cdf, self._uniform(count), right=True)
                ]
            else:
                assert t.hidden_pair is not None
                ids[rows, :4] = (
                    self._residual(count, 4) if k == 2 else self._eight(count)
                )
                ids[rows, 4:] = t.hidden[
                    _six_ids(t.hidden_pair, self._uniform(2, count))
                ]
        return ids

    def draw(self, n: int, order: int, subgroup: int) -> torch.Tensor:
        if order == 6:
            if self.tables.six_mix is not None:
                return self._directed_six(n)
            assert self.tables.six is not None
            return _six_ids(self.tables.six, self._uniform(6, n))
        if order == 4:
            return self._eight(n) if subgroup == 3 else self._residual(n, 4)
        kind = torch.searchsorted(self.tables.mix, self._uniform(n), right=True)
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
                ids[rows, 4] = self.tables.hidden[
                    torch.searchsorted(
                        self.tables.hidden_cdf, self._uniform(count), right=True
                    )
                ]
        return ids

    def _pack(self, n: int, key: tuple[int, ...]) -> torch.Tensor:
        ids = self.draw(n, key[0], key[-1])
        packed = self._pack_effects(ids)
        self.records += len(ids)
        return packed

    def _pack_effects(self, ids: torch.Tensor) -> torch.Tensor:
        packed = self.tables.effects.index_select(0, ids[:, 0])
        for column in ids.T[1:]:
            packed.bitwise_xor_(self.tables.effects.index_select(0, column))
        return packed

    def draw_batch(
        self, n: int, seed: int, key: tuple[int, ...], index: int
    ) -> torch.Tensor:
        """Address a batch independently of device count and rejection history."""
        stream = np.random.SeedSequence(seed, spawn_key=(0, 3, len(key), *key, index))
        self.generator.manual_seed(int(stream.generate_state(1, dtype=np.uint64)[0]))
        return self._pack(n, key)

    def batches(
        self, shots: int, batch: int, seed: int, key: tuple[int, ...]
    ) -> Iterator[torch.Tensor]:
        stream = np.random.SeedSequence(seed, spawn_key=(0, 2, len(key), *key))
        self.generator.manual_seed(int(stream.generate_state(1, dtype=np.uint64)[0]))
        for start in range(0, shots, batch):
            yield self._pack(min(batch, shots - start), key)
