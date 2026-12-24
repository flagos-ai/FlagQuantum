"""Bounded deterministic path search for large binary-bond networks."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from functools import lru_cache
from random import Random

import torch

from ..models import TensorNetworkContractionPlan
from .tail import _select_search_masks
from .tree_refine import (
    MIN_ROTATION_PEAK_ELEMENTS,
    _binary_masks,
    _path_cost,
    _refine_masks,
)

Path = tuple[tuple[int, int], ...]
HeapEntry = tuple[int, int, int, int, int]

# A fixed seed count makes planning deterministic and bounds work independently
# of wall-clock jitter. H800 replay first showed a gain at W16, where the peak
# intermediate contains 2**16 elements.
BINARY_SEARCH_TRIALS = 64
BINARY_SEARCH_POOL_SIZE = 4
# Tree rotation makes a cheap quality estimate for every randomized seed. Only
# the strongest estimates need the more expensive exact suffix DP.
BINARY_SEARCH_SUFFIX_CANDIDATES = 4
MIN_BINARY_SEARCH_PEAK_ELEMENTS = 1 << 16


@dataclass(frozen=True, slots=True)
class _BinarySearchState:
    """Immutable initial graph state shared by the deterministic seed trials."""

    owner0: tuple[int, ...]
    owner1: tuple[int, ...]
    touches: tuple[tuple[int, ...], ...]
    sizes: tuple[int, ...]
    heap: tuple[HeapEntry, ...]
    smallest: tuple[tuple[int, int], ...]


def search_binary_path(
    plan: TensorNetworkContractionPlan,
    path: Path,
) -> tuple[Path, bool]:
    """Return a lower-cost binary path while retaining the supplied incumbent.

    The incumbent is always part of the portfolio. A candidate must match or
    reduce products, writes and peak intermediate size, then improve
    ``products + writes``. This conservative ordering avoided the FP32 W20
    write-heavier candidate that was slower despite fewer multiply terms.
    """
    if len(path) < 2:
        return path, False
    masks = _binary_masks(plan)
    if masks is None:
        return path, False
    original = _path_cost(masks, path)
    if original[2] < MIN_BINARY_SEARCH_PEAK_ELEMENTS:
        return path, False
    double = plan.nodes[0].tensor.dtype == torch.complex128
    return _search_cached(masks, path, double)


@lru_cache(maxsize=64)
def _search_cached(
    masks: tuple[int, ...],
    incumbent: Path,
    double: bool,
) -> tuple[Path, bool]:
    """Cache only immutable masks, pair indices and precision."""
    incumbent_cost = _path_cost(masks, incumbent)
    best = incumbent
    best_cost = incumbent_cost
    raw_best = incumbent
    raw_best_cost = incumbent_cost
    seen = {incumbent}
    initial_state = _prepare_binary_search(masks)
    suffix_candidates: list[tuple[tuple[int, int, int, int], int, Path]] = []

    for seed in range(BINARY_SEARCH_TRIALS):
        raw = _randomized_binary_path(
            masks,
            seed=seed,
            pool_size=BINARY_SEARCH_POOL_SIZE,
            initial_state=initial_state,
        )
        raw_cost = _path_cost(masks, raw)
        if raw_cost[2] >= MIN_ROTATION_PEAK_ELEMENTS:
            refined, _ = _refine_masks(masks, raw, raw_cost)
        else:
            refined = raw
        refined_cost = _path_cost(masks, refined)
        suffix_candidates.append((_search_rank(refined_cost), seed, raw))

        if refined not in seen:
            seen.add(refined)
            if (
                refined_cost[2] <= incumbent_cost[2]
                and refined_cost[0] <= incumbent_cost[0]
                and refined_cost[1] <= incumbent_cost[1]
                and _search_rank(refined_cost) < _search_rank(raw_best_cost)
            ):
                raw_best = refined
                raw_best_cost = refined_cost

    suffix_candidates.sort()
    # Reuse the bounded suffix DP without paying for the incumbent-only
    # multistart portfolio or repeating suffix DP for every randomized seed.
    for _, _, raw in suffix_candidates[:BINARY_SEARCH_SUFFIX_CANDIDATES]:
        tail, _ = _select_search_masks(masks, raw)
        tail_cost = _path_cost(masks, tail)
        if tail_cost[2] >= MIN_ROTATION_PEAK_ELEMENTS:
            refined, _ = _refine_masks(masks, tail, tail_cost)
        else:
            refined = tail
        if refined in seen:
            continue
        seen.add(refined)
        cost = _path_cost(masks, refined)
        if (
            cost[2] > incumbent_cost[2]
            or cost[0] > incumbent_cost[0]
            or cost[1] > incumbent_cost[1]
        ):
            continue
        if _search_rank(cost) < _search_rank(best_cost):
            best = refined
            best_cost = cost
    # Preserve the suffix-DP winner when a raw-tree rotation only ties it.
    if _search_rank(raw_best_cost) < _search_rank(best_cost):
        best = raw_best
        best_cost = raw_best_cost
    return best, best != incumbent


def _search_rank(cost: tuple[int, int, int]) -> tuple[int, int, int, int]:
    """Rank products and writes equally before peak memory and tie-breakers."""
    products, writes, peak = cost
    return products + writes, peak, writes, products


def _prepare_binary_search(masks: tuple[int, ...]) -> _BinarySearchState:
    """Build the graph state that every randomized seed starts from."""
    n = len(masks)
    sizes = [mask.bit_count() for mask in masks]
    max_bits = max(1, max(masks).bit_length())
    owner0 = [-1] * max_bits
    owner1 = [-1] * max_bits
    touches: list[tuple[int, ...]] = []
    for node_id, mask in enumerate(masks):
        indices = []
        remaining = mask
        while remaining:
            bit = remaining & -remaining
            index = bit.bit_length() - 1
            remaining ^= bit
            indices.append(index)
            if owner0[index] < 0:
                owner0[index] = node_id
            elif owner1[index] < 0:
                owner1[index] = node_id
            else:
                raise ValueError("randomized binary search requires binary bonds")
        touches.append(tuple(indices))

    heap: list[HeapEntry] = []
    seen = [0] * max(1, 2 * n - 1)
    stamp = 0
    for new_id in range(n):
        stamp += 1
        new_mask = masks[new_id]
        new_size = sizes[new_id]
        neighbors: list[int] = []
        for index in touches[new_id]:
            other = owner0[index]
            if other == new_id:
                other = owner1[index]
            if other >= 0 and other != new_id and seen[other] != stamp:
                seen[other] = stamp
                neighbors.append(other)
        for other in neighbors:
            common = (new_mask & masks[other]).bit_count()
            if not common:
                continue
            other_size = sizes[other]
            output = new_size + other_size - 2 * common
            union = new_size + other_size - common
            left, right = sorted((new_id, other))
            heapq.heappush(heap, (-common, output, union, left, right))

    smallest = [(sizes[index], index) for index in range(n)]
    heapq.heapify(smallest)
    return _BinarySearchState(
        tuple(owner0),
        tuple(owner1),
        tuple(touches),
        tuple(sizes),
        tuple(heap),
        tuple(smallest),
    )


def _randomized_binary_path(
    masks: tuple[int, ...],
    *,
    seed: int,
    pool_size: int,
    initial_state: _BinarySearchState | None = None,
) -> Path:
    """Generate a quality-first randomized greedy contraction path.

    Pair scores keep the connected-first quality order. The random choice uses
    the planner's squared-uniform bias over the best available candidates.
    """
    if pool_size < 1:
        raise ValueError("pool_size must be positive")
    if len(masks) < 2:
        return ()
    if initial_state is None:
        initial_state = _prepare_binary_search(masks)
    rng = Random(seed)
    random = rng.random
    heappop = heapq.heappop
    heappush = heapq.heappush
    values = list(masks)
    sizes = list(initial_state.sizes)
    alive = [True] * len(masks)
    owner0 = list(initial_state.owner0)
    owner1 = list(initial_state.owner1)
    touches = list(initial_state.touches)
    heap = list(initial_state.heap)
    smallest = list(initial_state.smallest)
    # Live node IDs grow monotonically, so a bitset maps one to its current
    # pair position by counting surviving lower IDs in a single C-level op.
    live_nodes = (1 << len(masks)) - 1
    seen = [0] * (2 * len(masks) - 1)
    stamp = 0

    path: list[tuple[int, int]] = []
    next_id = len(masks)
    active_count = len(masks)
    while active_count > 1:
        valid: list[tuple[int, int, int, int, int]] = []
        while heap and len(valid) < pool_size:
            entry = heappop(heap)
            _, _, _, left, right = entry
            if alive[left] and alive[right]:
                valid.append(entry)
        if valid:
            choices = min(pool_size, len(valid))
            rank = min(choices - 1, int(random() ** 2 * choices))
            entry = valid[rank]
            new_size = entry[1]
            _, _, _, left, right = entry
            for index, unused in enumerate(valid):
                if index != rank:
                    heappush(heap, unused)
        else:
            chosen: list[int] = []
            while smallest and len(chosen) < 2:
                _, node_id = heappop(smallest)
                if alive[node_id]:
                    chosen.append(node_id)
            left = chosen[0]
            right = chosen[1]
            if right < left:
                left, right = right, left
        left_pos = (live_nodes & ((1 << left) - 1)).bit_count()
        right_pos = (live_nodes & ((1 << right) - 1)).bit_count()
        if right_pos < left_pos:
            left_pos, right_pos = right_pos, left_pos
        path.append((left_pos, right_pos))
        left_mask = values[left]
        right_mask = values[right]
        merged = left_mask ^ right_mask
        if not valid:
            new_size = merged.bit_count()
        alive[left] = False
        alive[right] = False
        live_nodes &= ~((1 << left) | (1 << right))
        live_nodes |= 1 << next_id
        # A binary edge belongs to at most two active tensors. Update only the
        # buckets touched by this contraction instead of rescanning every pair.
        for node in (left, right):
            for index in touches[node]:
                if owner0[index] == node:
                    owner0[index] = owner1[index]
                    owner1[index] = -1
                elif owner1[index] == node:
                    owner1[index] = -1
        indices = []
        remaining = merged
        while remaining:
            bit = remaining & -remaining
            index = bit.bit_length() - 1
            remaining ^= bit
            indices.append(index)
            if owner0[index] < 0:
                owner0[index] = next_id
            else:
                if owner1[index] >= 0:
                    raise ValueError("randomized binary search requires binary bonds")
                owner1[index] = next_id
        touches.append(tuple(indices))
        values.append(merged)
        sizes.append(new_size)
        alive.append(True)
        heappush(smallest, (new_size, next_id))
        # Score pairs incident on the merged tensor. Live node IDs grow
        # monotonically, so every neighbor sorts before ``next_id``.
        stamp += 1
        neighbors: list[int] = []
        for index in touches[next_id]:
            other = owner0[index]
            if other == next_id:
                other = owner1[index]
            if other >= 0 and other != next_id and seen[other] != stamp:
                seen[other] = stamp
                neighbors.append(other)
        for other in neighbors:
            common = (merged & values[other]).bit_count()
            if not common:
                continue
            total_size = new_size + sizes[other]
            heappush(
                heap,
                (
                    -common,
                    total_size - 2 * common,
                    total_size - common,
                    other,
                    next_id,
                ),
            )
        next_id += 1
        active_count -= 1
    return tuple(path)
