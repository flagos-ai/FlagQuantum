"""Bounded path selection for the expensive end of a qubit contraction."""

from __future__ import annotations

from functools import lru_cache
from random import Random

import torch

from ..models import TensorNetworkContractionPlan

Path = tuple[tuple[int, int], ...]

# Exhaustive suffix DP grows as 3**window. Replay across random, brickwall and
# grid networks retains the useful improvements at 11 nodes while cutting the
# transition count to roughly one third of the previous 12-node window.
TAIL_DP_WINDOW = 11


def select_tail(plan: TensorNetworkContractionPlan, path: Path) -> tuple[Path, str]:
    """Keep the greedy prefix. Minimize multiply-adds plus intermediate writes.

    Each non-output qubit index occurs twice. XOR therefore represents the
    boundary of a subset, and OR counts the dimensions of one pair product.
    Unit axes contribute no cost. Leave general hyperedges to the planner.
    """
    if len(path) < 2 or plan.n_qubits < 16:
        return path, "quality_greedy"
    labels: dict[int, int] = {}
    counts: dict[int, int] = {}
    live = []
    for node in plan.nodes:
        mask = 0
        for label, size in zip(node.labels, node.tensor.shape, strict=True):
            if size == 1:
                continue
            if size != 2:
                return path, "quality_greedy"
            bit = labels.setdefault(label, 1 << len(labels))
            counts[label] = counts.get(label, 0) + 1
            mask |= bit
        live.append(mask)
    outputs = set(plan.output_labels)
    if any(n != (1 if k in outputs else 2) for k, n in counts.items()):
        return path, "quality_greedy"

    double = plan.nodes[0].tensor.dtype == torch.complex128
    return _select_cached(tuple(live), path, double)


@lru_cache(maxsize=64)
def _select_cached(
    masks: tuple[int, ...], path: Path, double: bool
) -> tuple[Path, str]:
    """Cache only immutable topology and pair indices, never tensors or plans."""
    return _select_masks(masks, path, double)


def _select_masks(masks: tuple[int, ...], path: Path, double: bool) -> tuple[Path, str]:
    """Select a tail without modifying the public scheduling cache."""
    baseline, strategy = _select_dp_masks(path, masks)
    if len(masks) < 22:
        return baseline, strategy
    # Keep the 512 MiB complex64 search threshold independent of graph admission.
    # Try reducing its footprint without changing admission limits.
    if not double and _cost(list(masks), baseline)[1] <= 2**26:
        return baseline, strategy
    refined = _multistart(list(masks), baseline)
    mode = "fp64" if double else "fp32"
    return (
        refined,
        strategy if refined == baseline else f"quality_greedy_{mode}_multistart",
    )


def _select_search_masks(masks: tuple[int, ...], path: Path) -> tuple[Path, str]:
    """Keep one randomized-search candidate cheap.

    The incumbent already uses the full ``select_tail`` portfolio, including
    multistart. Repeating that multistart portfolio for every randomized search
    seed nearly doubled FP32 planning time without changing any retained winner
    on the replay matrix. Candidate trials still receive the exact suffix DP
    and are followed by peak-preserving tree rotation.
    """
    return _select_dp_masks(path, masks)


def _select_dp_masks(path: Path, masks: tuple[int, ...]) -> tuple[Path, str]:
    live = list(masks)
    baseline = _optimal_suffix(path, live.copy())
    strategy = "quality_greedy" if baseline == path else "quality_greedy_tail_dp"
    return baseline, strategy


def _optimal_suffix(path: Path, live: list[int]) -> Path:
    cut = max(0, len(live) - TAIL_DP_WINDOW)
    for i, j in path[:cut]:
        merged = live[i] ^ live[j]
        live.pop(max(i, j))
        live.pop(min(i, j))
        live.append(merged)
    # Prohibit an increase in the original peak intermediate size.
    original = live.copy()
    peak = cost = 0
    for i, j in path[cut:]:
        a, b = original[i], original[j]
        size = 1 << (a ^ b).bit_count()
        peak = max(peak, size)
        cost += (1 << (a | b).bit_count()) + size
        original.pop(max(i, j))
        original.pop(min(i, j))
        original.append(a ^ b)

    total = 1 << len(live)
    masks = [0] * total
    popcounts = [0] * total
    scores = [cost + 1] * total
    split = [0] * total
    pair_count = len(live)
    subset_pairs = _SUBSET_PAIRS_CACHE.get(pair_count)
    build_subset_pairs = subset_pairs is None
    pair_rows: list[tuple[tuple[int, int], ...]] | None = None
    if build_subset_pairs:
        pair_rows = [()] * total
    powers = [
        1 << width for width in range(max(mask.bit_length() for mask in live) + 1)
    ]
    for subset in range(1, total):
        bit = subset & -subset
        previous = subset ^ bit
        mask = masks[previous] ^ live[bit.bit_length() - 1]
        masks[subset] = mask
        count = mask.bit_count()
        popcounts[subset] = count
        if previous == 0:
            scores[subset] = 0
            continue
        if pair_rows is not None:
            # Cache every split even when the peak bound skips evaluating this
            # subset so a later call with a higher peak sees the full table.
            first = (subset - 1) & subset
            half = subset >> 1
            current_pairs = []
            while first > half:
                current_pairs.append((first, subset ^ first))
                first = (first - 1) & subset
            pair_rows[subset] = tuple(current_pairs)
        size = powers[count]
        if size > peak:
            continue
        # Enumerate each unordered split once.
        bound = cost + 1 - size
        if pair_rows is not None:
            row = pair_rows[subset]
        else:
            assert subset_pairs is not None
            row = subset_pairs[subset]
        for a, b in row:
            partial = scores[a] + scores[b]
            if partial < bound:
                # The children are disjoint, so their union population follows
                # from the three cached subset populations without rebuilding
                # the union mask in the innermost transition loop.
                width = (popcounts[a] + popcounts[b] + count) >> 1
                candidate = partial + powers[width]
                if candidate < bound:
                    bound = candidate
                    split[subset] = a
        scores[subset] = bound + size
    if build_subset_pairs:
        assert pair_rows is not None
        _cache_subset_pairs(pair_count, tuple(pair_rows))
    if scores[-1] >= cost:
        return path
    active = [1 << i for i in range(len(live))]
    result = list(path[:cut])

    def emit(subset: int) -> None:
        a = split[subset]
        if not a:
            return
        b = subset ^ a
        emit(a)
        emit(b)
        i, j = active.index(a), active.index(b)
        result.append((i, j))
        active.remove(a)
        active.remove(b)
        active.append(subset)

    emit(total - 1)
    return tuple(result)


@lru_cache(maxsize=4)
def _subset_splits(size: int) -> tuple[tuple[int, ...], ...]:
    """Cache the ordered bipartitions used by suffix DP for a fixed arity."""
    total = 1 << size
    splits: list[tuple[int, ...]] = [()] * total
    for subset in range(1, total):
        if subset & (subset - 1) == 0:
            continue
        half = subset // 2
        first = (subset - 1) & subset
        ordered = []
        while first > half:
            ordered.append(first)
            first = (first - 1) & subset
        splits[subset] = tuple(ordered)
    return tuple(splits)


_SUBSET_PAIRS_CACHE: dict[int, tuple[tuple[tuple[int, int], ...], ...]] = {}


def _cache_subset_pairs(
    size: int, pairs: tuple[tuple[tuple[int, int], ...], ...]
) -> None:
    """Store split pairs with the same four-entry LRU bound as before."""
    _SUBSET_PAIRS_CACHE.pop(size, None)
    _SUBSET_PAIRS_CACHE[size] = pairs
    while len(_SUBSET_PAIRS_CACHE) > 4:
        _SUBSET_PAIRS_CACHE.pop(next(iter(_SUBSET_PAIRS_CACHE)))


def _subset_pairs(size: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Cache split pairs so the inner DP loop avoids an XOR per transition."""
    cached = _SUBSET_PAIRS_CACHE.pop(size, None)
    if cached is not None:
        _SUBSET_PAIRS_CACHE[size] = cached
        return cached
    total = 1 << size
    pairs: list[tuple[tuple[int, int], ...]] = [()] * total
    for subset in range(1, total):
        first = (subset - 1) & subset
        half = subset >> 1
        row: list[tuple[int, int]] = []
        while first > half:
            row.append((first, subset ^ first))
            first = (first - 1) & subset
        pairs[subset] = tuple(row)
    result = tuple(pairs)
    _cache_subset_pairs(size, result)
    return result


def _clear_subset_pairs() -> None:
    _SUBSET_PAIRS_CACHE.clear()


_subset_pairs.cache_clear = _clear_subset_pairs  # type: ignore[attr-defined]


def _cost(live: list[int], path: Path) -> tuple[int, int, int]:
    """Count complex products, written elements and peak output, without tensors."""
    active = live.copy()
    products = writes = peak = 0
    for i, j in path:
        x, y = active.pop(max(i, j)), active.pop(min(i, j))
        active.append(x ^ y)
        products += 1 << (x | y).bit_count()
        size = 1 << (x ^ y).bit_count()
        writes += size
        peak = max(peak, size)
    return products, writes, peak


def _candidate(live: list[int], bias: float, bonus: float, seed: int) -> Path:
    """Favor connected pairs that eliminate shared axes and consume large inputs."""
    rng = Random(seed)
    # Stable IDs keep surviving edges in the original traversal order.
    # Only edges incident on the new operand need fresh scores.
    active: list[int] = []
    masks = live.copy()
    sizes = [x.bit_count() for x in masks]
    edges: list[tuple[int, int, float]] = []

    def add(i: int) -> None:
        for j in active:
            common = (masks[i] & masks[j]).bit_count()
            if common:
                width = sizes[i] + sizes[j] - 2 * common
                score = width - bonus * common - bias * max(sizes[i], sizes[j])
                edges.append((j, i, score))
        active.append(i)

    for i in range(len(live)):
        add(i)
    pairs = []
    while len(active) > 1:
        best = float("inf")
        if edges:
            for j, i, base in edges:
                score = base + 1.5 * rng.random()
                if score < best:
                    best = score
                    lo, hi = j, i
            edges = [
                e
                for e in edges
                if e[0] != lo and e[1] != lo and e[0] != hi and e[1] != hi
            ]
        else:
            lo, hi = sorted(sorted(active, key=sizes.__getitem__)[:2])
        pairs.append((active.index(lo), active.index(hi)))
        active.remove(hi)
        active.remove(lo)
        masks.append(masks[lo] ^ masks[hi])
        sizes.append(masks[-1].bit_count())
        add(len(masks) - 1)
    return tuple(pairs)


def _multistart(masks: list[int], baseline: Path) -> Path:
    """Try bounded seeded suffixes for expensive or memory-heavy paths."""
    products, writes, peak = _cost(masks, baseline)
    if products < 2**24:
        return baseline
    # Two real components per intermediate. Keep the existing capture
    # estimate and peak as hard ceilings. This score is a ranking heuristic.
    original = best = products + 2 * writes
    result = baseline
    for count in (22, 28, 36):
        cut = len(masks) - count
        if cut < 0:
            continue
        live = masks.copy()
        for i, j in baseline[:cut]:
            live.append(live.pop(max(i, j)) ^ live.pop(min(i, j)))
        old_products, old_writes, _ = _cost(live, baseline[cut:])
        for bias in (0.9, 1.1):
            for bonus in (0.5, 0.0):
                for seed in (1, 2, 3):
                    candidate = _candidate(live, bias, bonus, seed)
                    work, size, high = _cost(live, candidate)
                    if high > peak or size > old_writes or work > old_products:
                        continue
                    score = original + work - old_products + 2 * (size - old_writes)
                    if score < best:
                        best = score
                        result = baseline[:cut] + candidate
    return result if 10 * best <= 9 * original else baseline
