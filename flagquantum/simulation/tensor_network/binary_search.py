"""Score closed binary networks without materializing every candidate tree."""

from __future__ import annotations

import heapq
import random
from bisect import bisect_left
from collections.abc import Sequence
from typing import NamedTuple

from .models import TensorNetworkNode
from .pair_search import _choose_greedy_pair, _pair_priority, _Priority

_Pairs = list[tuple[int, int]]


class _UnitNode(NamedTuple):
    labels: tuple[int, ...]


class _BinaryGraph(NamedTuple):
    neighbors: list[dict[int, int]]
    degrees: list[int]
    units: list[frozenset[int]]
    outputs: set[int]


def _binary_graph(
    nodes: Sequence[TensorNetworkNode], dims: dict[int, int], outputs: set[int]
) -> _BinaryGraph | None:
    """Require pairwise binary bonds and unit axes held open by scalar leaves."""
    if any(d not in (1, 2) for d in dims.values()) or any(
        dims.get(k) != 1 for k in outputs
    ):
        return None
    first: dict[int, int] = {}
    neighbors: list[dict[int, int]] = [{} for _ in nodes]
    degrees = []
    units = []
    held = outputs.copy()
    for i, node in enumerate(nodes):
        if len(set(node.labels)) != len(node.labels):
            return None
        unit = frozenset(k for k in node.labels if dims[k] == 1)
        units.append(unit)
        degree = len(node.labels) - len(unit)
        degrees.append(degree)
        if degree == 0:
            held.update(unit)
        for k in node.labels:
            if k in unit:
                continue
            j = first.get(k)
            if j is None:
                first[k] = i
            elif j < 0:
                return None
            else:
                first[k] = -1
                neighbors[i][j] = neighbors[j][i] = neighbors[i].get(j, 0) + 1
    if any(i >= 0 for i in first.values()) or any(not u <= held for u in units):
        return None
    return _BinaryGraph(neighbors, degrees, units, outputs)


def _search(
    graph: _BinaryGraph,
    rng: random.Random | None,
    pool_size: int,
    initial: list[_Priority] | None = None,
) -> tuple[tuple[int, int, int], _Pairs] | None:
    # While binary edges remain, only connected pairs compete. A scalar
    # leaf cannot participate, so no unit axis can be contracted yet.
    edges = [row.copy() for row in graph.neighbors]
    degrees = graph.degrees.copy()
    units = graph.units.copy()
    active = set(range(len(edges)))
    objective = "treewidth" if rng is None else "quality"
    limit = 1 if rng is None else pool_size
    heap: list[_Priority] = []
    pairs: _Pairs = []
    peak = cost = writes = 0

    def priority(i: int, j: int, shared: int) -> _Priority:
        # Compare exponents instead of powers of two. Stable insertion
        # IDs have the same order as positions in the shrinking list.
        work = degrees[i] + degrees[j] - shared
        return _pair_priority(objective, work, work - shared, shared, shared, i, j)

    # Seeded trials start with identical quality priorities. Only heap
    # membership changes, so immutable entries can share a shallow copy.
    if initial:
        heap = initial.copy()
    else:
        for j, row in enumerate(edges):
            heap.extend(priority(i, j, n) for i, n in row.items() if i < j)
        heapq.heapify(heap)
        if initial is not None:
            initial.extend(heap)
    bound = 3 * max(len(heap), len(edges))
    # Stale heap entries do not contribute to the random pool. Count
    # live edges so we can draw the same rank before popping candidates.
    links = len(heap)
    while links:
        rank = 0
        if rng is not None and pool_size > 1:
            width = min(links, limit)
            rank = min(width - 1, int((rng.random() ** 2) * width))
        pool: list[_Priority] = []
        while True:
            item = heapq.heappop(heap)
            if item[-1] in active and item[-2] in active:
                if len(pool) == rank:
                    i, j = item[-2:]
                    break
                pool.append(item)
        for item in pool:
            heapq.heappush(heap, item)
        pairs.append((i, j))
        active.remove(i)
        active.remove(j)
        z = len(edges)
        active.add(z)
        shared = edges[i].pop(j)
        del edges[j][i]
        work = degrees[i] + degrees[j] - shared
        size = work - shared
        degrees.append(size)
        units.append(units[i] | units[j])
        cost += 1 << work
        writes += 1 << size
        peak = max(peak, 1 << size)
        # The contracted edge disappears. Each shared neighbor also
        # replaces two candidates with one, regardless of bond multiplicity.
        links -= 1 + len(edges[i]) + len(edges[j])
        merged = edges[i]
        for k in merged:
            del edges[k][i]
        for k, n in edges[j].items():
            del edges[k][j]
            merged[k] = merged.get(k, 0) + n
        links += len(merged)
        edges.append(merged)
        edges[i] = {}
        edges[j] = {}
        for k, n in merged.items():
            edges[k][z] = n
            heapq.heappush(heap, priority(k, z, n))
        if len(heap) > bound:
            heap = [t for t in heap if t[-1] in active and t[-2] in active]
            heapq.heapify(heap)
    # Disconnected components are now scalars. Preserve the original
    # singleton tie breaks and random stream for the remaining merges.
    if len(active) > 32:
        return None
    ids = sorted(active)
    tail = [_UnitNode(tuple(units[i])) for i in ids]
    while len(ids) > 1:
        counts: dict[int, int] = {}
        for node in tail:
            for k in node.labels:
                counts[k] = counts.get(k, 0) + 1
        a, b, _, _, out = _choose_greedy_pair(
            tail,
            dims=dict.fromkeys(counts, 1),
            label_counts=counts,
            final_outputs=graph.outputs,
            objective=objective,
            random_state=rng,
            random_pool_size=pool_size,
        )
        pairs.append((ids[a], ids[b]))
        for idx in (b, a):
            ids.pop(idx)
            tail.pop(idx)
        ids.append(len(graph.neighbors) + len(pairs) - 1)
        tail.append(_UnitNode(out))
        peak = max(peak, 1)
        cost += 1
        writes += 1
    return (peak, cost, writes), pairs


def binary_order(
    graph: _BinaryGraph, repeats: int, seed: int, pool_size: int, write_weight: int
) -> _Pairs | None:
    """Score the same baseline and seeded trials, then translate only the winner."""
    best: tuple[int, int, int, int] | None = None
    winner: _Pairs = []
    quality_heap: list[_Priority] = []
    for trial in range(-1, repeats):
        rng = None if trial < 0 else random.Random(int(seed) + trial)
        result = _search(
            graph, rng, pool_size, quality_heap if trial >= 0 and repeats > 1 else None
        )
        if result is None:
            return None
        (peak, cost, writes), pairs = result
        score = (peak, cost + write_weight * writes, writes, cost)
        if best is None or score < best:
            best = score
            winner = pairs
    live = list(range(len(graph.neighbors)))
    order: _Pairs = []
    for new, (i, j) in enumerate(winner, len(live)):
        a, b = bisect_left(live, i), bisect_left(live, j)
        order.append((a, b))
        live.pop(b)
        live.pop(a)
        live.append(new)
    return order
