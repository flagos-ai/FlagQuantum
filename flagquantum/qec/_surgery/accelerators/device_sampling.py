"""Tensor sampling for certified directed strata on one accelerator."""

from __future__ import annotations

from collections.abc import Hashable, Iterator
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.compute.local.pytorch import cuda_current_device, cuda_current_stream
from flagquantum.qec._surgery.cache.byte_cache import _ByteCache
from flagquantum.qec._surgery.certification.fifth_order import _Five
from flagquantum.qec._surgery.certification.four_anchor import _Anchor
from flagquantum.qec._surgery.certification.four_bound import _Support
from flagquantum.qec._surgery.certification.fourth_order import _Four
from flagquantum.qec._surgery.certification.sixth_order import _Six
from flagquantum.qec._surgery.sampling.paths import _Count
from flagquantum.qec._surgery.sampling.wide_sampling import _WideLaw


def _count_ids(negative_suffix: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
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
        four: _Four | _WideLaw,
        five: _Five | None,
        effects: NDArray[np.uint8],
        device: torch.device,
        count_rates: NDArray[np.float64] | None = None,
        six: _Six | None = None,
    ):
        self.device = device
        tensors: list[torch.Tensor] = []

        def upload(array: NDArray[Any]) -> torch.Tensor:
            # Complete each host copy before publishing to another stream.
            tensor = torch.from_numpy(np.ascontiguousarray(array)).to(
                device, non_blocking=False
            )
            tensors.append(tensor)
            return tensor

        self.effects = upload(effects)
        self.suffix = None
        self.six = None
        self.six_mix = None
        self.hidden_pair = None
        if six is not None:
            self.six_mix = upload(_cdf(six.mix))
            self.six = upload(six.visible)
            if six.hidden is not None:
                self.hidden_pair = upload(six.hidden)
        elif count_rates is not None:
            order = four.order + 1 if isinstance(four, _WideLaw) else 6
            self.suffix = upload(-np.stack(_Count(count_rates, order).suffix[:0:-1]))
        self.ids = upload(four.ids)
        self.wide_order = 0
        if isinstance(four, _WideLaw):
            self.wide_order = four.order
            self.visible = upload(four.indices)
            self.visible_cdf = upload(_cdf(four.prob))
            self.start = upload(four.start)
            self.end = upload(four.end)
            self.reach = upload(four.reach)
            # Break step ties by edge ID so duplicate edges become adjacent.
            self.rank = upload(
                four.steps * len(four.steps) + np.arange(len(four.steps))
            )
            self.acceptance = four.acceptance
            self.tensors = tuple(tensors)
            self.size = sum(t.untyped_storage().nbytes() for t in self.tensors)
            return
        self.first = upload(four.first)
        self.steps = upload(four.steps)
        self.after = upload(four.after)
        self.acceptance = four.acceptance
        self.support_keys = None
        self.pairs = None
        self.anchor = None
        if isinstance(four.support, _Anchor):
            support = four.support
            if support.direct is not None:
                raise ValueError(
                    "device sampling does not support direct anchor indices"
                )
            # First N rows select a star. Remaining rows name a repeated
            # pair, whose last two edges use the full suffix after b.
            size = len(support.first)
            self.anchor = upload(support.proposal / support.proposal[-1])
            self.lead = upload(np.r_[np.arange(size), support.a])
            self.second = upload(np.r_[np.arange(size), support.b])
            values = np.vstack((support.cdf, support.full))
            values /= np.where(values[:, -1:] > 0, values[:, -1:], 1.0)
            self.successors = upload(values)
            self.links = upload(support.links)
            self.ordered = upload(support.order)
            self.starts = upload(support.first)
            self.other = upload(support.other)
            self.stop = upload(support.stop)
            self.paired = support.paired
        elif isinstance(four.support, _Support):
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
        self.residual = None
        if eight is not None:
            if eight.residual is not None:
                assert eight.cdf is not None
                # At most 2048 projected edges. Copy the read-only certificate.
                self.residual = upload(eight.residual.astype(np.int16))
                self.residual_cdf = upload(eight.cdf / eight.cdf[-1])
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
# Proof-backed tables include the surviving words and their double CDF.
# Keep these large entries from evicting ordinary sampling tables.
_proof_sampling_tables = _ByteCache[_SamplingTables](limit=2, budget=384 * 1024**2)


class _DeviceSampler:
    """Own a private random stream and counters for one estimate."""

    def __init__(
        self,
        four: _Four | _WideLaw,
        five: _Five | None,
        effects: NDArray[np.uint8],
        device: torch.device,
        *,
        partition_key: Hashable | None = None,
        count_rates: NDArray[np.float64] | None = None,
        six: _Six | None = None,
    ):
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", cuda_current_device())
        self.device = device
        self.generator = torch.Generator(device=device)
        self.records = 0

        def build() -> _SamplingTables:
            return _SamplingTables(four, five, effects, device, count_rates, six)

        store = _sampling_tables
        if isinstance(four, _WideLaw):
            if partition_key is not None:
                partition_key = ("wide", four.order, partition_key)
        elif four.eight is not None and four.eight.residual is not None:
            token = four.eight.proof_token
            # An untracked residual must never alias the ordinary partition.
            partition_key = (
                (partition_key, token)
                if token is not None and partition_key is not None
                else None
            )
            store = _proof_sampling_tables
        if device.type != "cuda" or partition_key is None:
            self.tables = build()
        else:
            self.tables = store.get(
                (partition_key, device, count_rates is not None, six is not None), build
            )
            # An eviction may release the last reference while a consumer's
            # kernels on another stream are still using these allocations.
            stream = cuda_current_stream(device)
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
        if self.tables.residual is not None:
            rows = torch.searchsorted(
                self.tables.residual_cdf, self._uniform(n), right=True
            )
            return self._resolve(self.tables.residual[rows].long())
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
        return self._resolve(torch.stack(columns, dim=1))

    def _resolve(self, edges: torch.Tensor) -> torch.Tensor:
        n = len(edges)
        low, high = self.tables.offsets[edges], self.tables.offsets[edges + 1] - 1
        u = self._uniform(n, 4)
        for _ in range(self.tables.depth):
            mid = (low + high) // 2
            advance = self.tables.mechanisms[mid] <= u
            low = torch.where(advance, mid + 1, low)
            high = torch.where(advance, high, mid)
        return self.tables.valid[low]

    def _anchor_edges(self, n: int) -> torch.Tensor:
        """Draw in detector order, counting overlapping proposals only once."""
        t = self.tables
        assert t.anchor is not None
        size = len(t.starts)
        k = torch.searchsorted(t.anchor, self._uniform(n), right=True)
        repeat = k >= size
        a, row = t.lead[k], t.second[k]
        suffix = row + repeat.long() * size
        draws = _select(t.successors, suffix[:, None], self._uniform(n, 3))
        draws[:, 0] = torch.where(repeat, row, draws[:, 0])
        b, c, d = draws.sort(1).values.T
        keep = (a < b) & (b < c) & (c < d)
        star = t.links[a, b] & t.links[a, c] & t.links[a, d]
        stop = t.stop[a]
        earliest = torch.minimum(torch.minimum(t.other[a], t.other[b]), stop)
        silent = (t.starts[c] == t.starts[d]) | (
            earliest == torch.minimum(t.starts[c], stop)
        )
        keep &= ~repeat | (~star & silent)
        if t.paired:
            keep &= ((t.starts[a] == t.starts[b]) & silent) | (
                t.links[b, c] & t.links[b, d]
            )
        edges = t.ordered[torch.stack((a, b, c, d), dim=1)]
        path = edges.gather(1, t.steps[edges].argsort(dim=1))
        keep &= ~t.after[path[:, :-1], path[:, 1:]].all(1)
        keep &= self._terminal(edges) < t.threshold
        return edges[keep]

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
            support_keys = self.tables.support_keys
            assert support_keys is not None
            order = support_keys[edges].argsort(dim=1)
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
            self.tables.acceptance
            if order == 4 or self.tables.wide_order
            else self.tables.five_acceptance
        )
        anchored = order == 4 and self.tables.anchor is not None
        chunks = []
        remaining = n
        while remaining:
            if self.tables.wide_order:
                accepted = self._wide_candidates(
                    _proposal_size(n, remaining, acceptance)
                )
            elif anchored:
                accepted = self._anchor_edges(_proposal_size(n, remaining, acceptance))
            else:
                accepted = self._rejection_step(n, remaining, order, acceptance)
            chunks.append(accepted[:remaining])
            remaining -= len(chunks[-1])
        ids = torch.cat(chunks)
        return self._resolve(ids) if anchored else ids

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
                ids[rows] = t.visible[_count_ids(t.six, self._uniform(6, count))]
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
                    _count_ids(t.hidden_pair, self._uniform(2, count))
                ]
        return ids

    def _wide_candidates(self, size: int) -> torch.Tensor:
        table = self.tables
        # Draw mechanisms before projection to preserve parallel fault odds.
        indices = torch.searchsorted(
            table.visible_cdf, self._uniform(size, table.wide_order), right=True
        )
        candidates = table.visible[indices]
        edges = table.ids[candidates]
        ordered = edges.gather(1, table.rank[edges].argsort(dim=1))
        left, right = ordered[:, :-1], ordered[:, 1:]
        distinct = (left != right).all(dim=1)
        chain = table.reach[table.end[left], table.start[right]].all(dim=1)
        return candidates[distinct & ~chain]

    def draw(self, n: int, order: int, subgroup: int) -> torch.Tensor:
        suffix = self.tables.suffix
        if suffix is not None and order == len(suffix):
            return _count_ids(suffix, self._uniform(order, n))
        if self.tables.wide_order:
            if order != self.tables.wide_order or subgroup != 1:
                raise ValueError("expected the certified leading-order residual")
            return self._residual(n, order)
        if order == 6:
            return self._directed_six(n)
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
