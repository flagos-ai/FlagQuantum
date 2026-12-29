"""Pair scoring and connected candidate selection for TN path search."""

from __future__ import annotations

import heapq
import random
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from math import prod
from typing import NamedTuple, Protocol, SupportsInt


class _Labeled(Protocol):
    @property
    def labels(self) -> tuple[int, ...]: ...


def _product(values: Iterable[SupportsInt]) -> int:
    return prod(int(value) for value in values)


def _estimate_pair(
    left: _Labeled,
    right: _Labeled,
    *,
    dims: Mapping[int, int],
    label_counts: Mapping[int, int],
    final_outputs: set[int],
) -> tuple[int, int, tuple[int, ...], tuple[int, ...]]:
    """Score and partition the ordered union in one pass."""
    outputs: list[int] = []
    contracted: list[int] = []
    cost = size = 1
    shared = set(left.labels).intersection(right.labels)
    for label in dict.fromkeys(left.labels + right.labels):
        dim = int(dims[label])
        cost *= dim
        count = label_counts.get(label, 0)
        if label not in final_outputs and (
            count == 1 or (count == 2 and label in shared)
        ):
            contracted.append(label)
        else:
            outputs.append(label)
            size *= dim
    return cost, size, tuple(outputs), tuple(contracted)


_Priority = tuple[int, int, int, int, int, int]


def _pair_priority(
    objective: str,
    cost: int,
    intermediate: int,
    contracted: int,
    shared: int,
    left: int,
    right: int,
) -> _Priority:
    # Indices uniquely identify a pair, so no later tie breaker is needed.
    if objective in {"memory", "treewidth"}:
        return intermediate, cost, -contracted, -shared, left, right
    return -contracted, intermediate, cost, -shared, left, right


class _OperandSize(NamedTuple):
    labels: set[int]
    volume: int
    retained: int
    singletons: int


class _ConnectedPairs:
    """Keep the quality search frontier in the same order as a full rescan.

    Surviving operands stay in insertion order, so immutable IDs give exactly
    the same tie breaks as current list indices. For two surviving nodes,
    a label outside the pair still has an outside owner after a merge:
    the merged node keeps it while the pair needs it. Thus even hyperedges
    cannot change the pair's output labels or priority.
    """

    def __init__(
        self,
        nodes: Sequence[_Labeled],
        dims: Mapping[int, int],
        counts: Mapping[int, int],
        outputs: set[int],
        objective: str,
    ) -> None:
        self.dims = dims
        self.counts = counts
        self.outputs = outputs
        self.objective = objective
        self.ids: list[int] = []
        self.nodes: dict[int, _OperandSize] = {}
        self.owners: dict[int, set[int]] = {}
        self.heap: list[_Priority] = []
        self.next_id = 0
        for node in nodes:
            self._append(node)
        self.heap_limit = 3 * max(len(nodes), len(self.heap))

    def fork(self, counts: Mapping[int, int]) -> _ConnectedPairs:
        """Start a trial with its own label counts, owners and live pairs."""
        trial = copy(self)
        trial.counts = counts
        trial.ids = self.ids.copy()
        # A merge replaces whole size records. Their label sets are read only.
        trial.nodes = self.nodes.copy()
        trial.owners = {k: owners.copy() for k, owners in self.owners.items()}
        trial.heap = self.heap.copy()
        return trial

    def _append(self, node: _Labeled) -> None:
        right = self.next_id
        self.next_id += 1
        self.ids.append(right)
        volume = retained = 1
        singletons = 0
        neighbors: set[int] = set()
        for label in node.labels:
            dimension = int(self.dims[label])
            volume *= dimension
            if self.counts[label] == 1 and label not in self.outputs:
                singletons += 1
            else:
                retained *= dimension
            if dimension > 1:
                owners = self.owners.setdefault(label, set())
                neighbors.update(owners)
                owners.add(right)
        self.nodes[right] = _OperandSize(set(node.labels), volume, retained, singletons)
        for left in neighbors:
            score = self._score(left, right)
            heapq.heappush(self.heap, score)

    def _score(self, left: int, right: int) -> _Priority:
        """Score unique-label operands without constructing ordered outputs.

        The product of volumes counts each common dimension twice. Remove
        one copy for the union and both copies for contracted bonds. An
        unshared input label cannot become a singleton on a surviving node
        because a merge outside that node retains the other occurrence.
        """
        a, b = self.nodes[left], self.nodes[right]
        shared = 0
        common = reduced = 1
        contracted = a.singletons + b.singletons
        for label in a.labels & b.labels:
            dimension = int(self.dims[label])
            common *= dimension
            if dimension > 1:
                shared += 1
            if self.counts[label] == 2 and label not in self.outputs:
                reduced *= dimension
                contracted += 1
        cost = a.volume * b.volume // common
        size = a.retained * b.retained // (common * reduced)
        return _pair_priority(
            self.objective, cost, size, contracted, shared, left, right
        )

    def update(self, i: int, j: int, node: _Labeled) -> None:
        right = self.nodes.pop(self.ids[j])
        left = self.nodes.pop(self.ids[i])
        for index, old in ((j, right), (i, left)):
            identifier = self.ids.pop(index)
            for label in old.labels:
                if self.dims[label] > 1:
                    self.owners[label].remove(identifier)
        # High-degree intermediates can leave many stale entries behind.
        if len(self.heap) > self.heap_limit:
            self.heap = [
                item
                for item in self.heap
                if item[-2] in self.nodes and item[-1] in self.nodes
            ]
            heapq.heapify(self.heap)
        self._append(node)

    def choose(
        self, rng: random.Random | None, pool_size: int
    ) -> tuple[int, int] | None:
        pool: list[_Priority] = []
        limit = pool_size if rng is not None else 1
        while self.heap and len(pool) < max(1, limit):
            item = heapq.heappop(self.heap)
            if item[-2] in self.nodes and item[-1] in self.nodes:
                pool.append(item)
        if not pool:
            return None
        rank = 0
        if rng is not None and pool_size > 1:
            rank = min(len(pool) - 1, int((rng.random() ** 2) * len(pool)))
        _, _, _, _, left, right = pool.pop(rank)
        for item in pool:
            heapq.heappush(self.heap, item)
        return bisect_left(self.ids, left), bisect_left(self.ids, right)


def _choose_greedy_pair(
    nodes: Sequence[_Labeled],
    *,
    dims: Mapping[int, int],
    label_counts: Mapping[int, int],
    final_outputs: set[int],
    objective: str = "balanced",
    random_state: random.Random | None = None,
    random_pool_size: int = 1,
) -> tuple[int, int, int, int, tuple[int, ...]]:
    candidates: list[
        tuple[
            _Priority,
            tuple[int, int, int, int, tuple[int, ...]],
        ]
    ] = []
    candidate_pairs: Iterable[tuple[int, int]] = (
        (left_idx, right_idx)
        for left_idx in range(len(nodes))
        for right_idx in range(left_idx + 1, len(nodes))
    )
    if objective in {"quality", "treewidth"}:
        label_nodes: dict[int, list[int]] = {}
        for node_index, node in enumerate(nodes):
            for label in node.labels:
                if dims[label] <= 1:
                    continue
                label_nodes.setdefault(int(label), []).append(node_index)
        connected_pairs = {
            (left_idx, right_idx)
            for node_indices in label_nodes.values()
            for position, left_idx in enumerate(node_indices)
            for right_idx in node_indices[position + 1 :]
            if left_idx != right_idx
        }
        if connected_pairs:
            candidate_pairs = sorted(
                (min(left_idx, right_idx), max(left_idx, right_idx))
                for left_idx, right_idx in connected_pairs
            )
    for left_idx, right_idx in candidate_pairs:
        cost, intermediate, output_labels, contracted = _estimate_pair(
            nodes[left_idx],
            nodes[right_idx],
            dims=dims,
            label_counts=label_counts,
            final_outputs=final_outputs,
        )
        shared = sum(
            dims[label] > 1
            for label in set(nodes[left_idx].labels) & set(nodes[right_idx].labels)
        )
        contracted_count = len(contracted)
        score = _pair_priority(
            objective, cost, intermediate, contracted_count, shared, left_idx, right_idx
        )
        candidates.append(
            (
                score,
                (left_idx, right_idx, cost, intermediate, output_labels),
            )
        )
    if not candidates:
        raise ValueError("Tensor network requires at least two nodes to contract.")
    if random_state is None or random_pool_size <= 1:
        return min(candidates, key=lambda item: item[0])[1]
    candidates.sort(key=lambda item: item[0])
    pool_size = min(int(random_pool_size), len(candidates))
    rank = min(
        pool_size - 1,
        int((random_state.random() ** 2) * pool_size),
    )
    return candidates[rank][1]
