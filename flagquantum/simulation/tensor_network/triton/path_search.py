"""Bounded deterministic path search for large binary-bond networks."""

from __future__ import annotations

import heapq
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

# A fixed seed count makes planning deterministic and bounds work independently
# of wall-clock jitter. H800 replay first showed a gain at W16, where the peak
# intermediate contains 2**16 elements.
BINARY_SEARCH_TRIALS = 64
BINARY_SEARCH_POOL_SIZE = 4
MIN_BINARY_SEARCH_PEAK_ELEMENTS = 1 << 16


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
    seen = {incumbent}

    for seed in range(BINARY_SEARCH_TRIALS):
        raw = _randomized_binary_path(
            masks,
            seed=seed,
            pool_size=BINARY_SEARCH_POOL_SIZE,
        )
        # Reuse the bounded suffix DP without paying for the incumbent-only
        # multistart portfolio on every randomized seed.
        tail, _ = _select_search_masks(masks, raw)
        tail_cost = _path_cost(masks, tail)
        if tail_cost[2] >= MIN_ROTATION_PEAK_ELEMENTS:
            refined, _ = _refine_masks(masks, tail, tail_cost)
        else:
            refined = tail
        if refined in seen:
            continue
        seen.add(refined)
        products, writes, peak = _path_cost(masks, refined)
        if (
            peak > incumbent_cost[2]
            or products > incumbent_cost[0]
            or writes > incumbent_cost[1]
        ):
            continue
        cost = (products, writes, peak)
        if _search_rank(cost) < _search_rank(best_cost):
            best = refined
            best_cost = cost
    return best, best != incumbent


def _search_rank(cost: tuple[int, int, int]) -> tuple[int, int, int, int]:
    """Rank products and writes equally before peak memory and tie-breakers."""
    products, writes, peak = cost
    return products + writes, peak, writes, products


def _randomized_binary_path(
    masks: tuple[int, ...],
    *,
    seed: int,
    pool_size: int,
) -> Path:
    """Generate a quality-first randomized greedy contraction path.

    Pair scores keep the connected-first quality order. The random choice uses
    the planner's squared-uniform bias over the best available candidates.
    """
    if pool_size < 1:
        raise ValueError("pool_size must be positive")
    rng = Random(seed)
    values = list(masks)
    sizes = [mask.bit_count() for mask in values]
    active = list(range(len(masks)))
    alive = [True] * len(masks)
    owners: dict[int, set[int]] = {}
    heap: list[tuple[int, int, int, int, int]] = []

    def bit_indices(mask: int):
        while mask:
            bit = mask & -mask
            yield bit.bit_length() - 1
            mask ^= bit

    for node_id, mask in enumerate(values):
        for index in bit_indices(mask):
            owners.setdefault(index, set()).add(node_id)

    def push_pairs(new_id: int) -> None:
        new_mask = values[new_id]
        new_size = sizes[new_id]
        neighbors: set[int] = set()
        for index in bit_indices(new_mask):
            neighbors.update(owners[index])
        neighbors.discard(new_id)
        for other in neighbors:
            other_mask = values[other]
            common = (new_mask & other_mask).bit_count()
            if not common:
                continue
            other_size = sizes[other]
            output = new_size + other_size - 2 * common
            union = new_size + other_size - common
            left, right = sorted((new_id, other))
            heapq.heappush(heap, (-common, output, union, left, right))

    for node_id in active:
        push_pairs(node_id)

    path: list[tuple[int, int]] = []
    next_id = len(masks)
    while len(active) > 1:
        valid: list[tuple[int, int, int, int, int]] = []
        while heap and len(valid) < pool_size:
            entry = heapq.heappop(heap)
            _, _, _, left, right = entry
            if alive[left] and alive[right]:
                valid.append(entry)
        for entry in valid:
            heapq.heappush(heap, entry)
        if valid:
            choices = min(pool_size, len(valid))
            rank = min(choices - 1, int(rng.random() ** 2 * choices))
            _, _, _, left, right = valid[rank]
        else:
            smallest = sorted(
                active,
                key=lambda item: (sizes[item], item),
            )
            left, right = sorted(smallest[:2])
        left_pos = active.index(left)
        right_pos = active.index(right)
        path.append((min(left_pos, right_pos), max(left_pos, right_pos)))
        left_mask = values[left]
        right_mask = values[right]
        merged = left_mask ^ right_mask
        active.remove(left)
        active.remove(right)
        alive[left] = False
        alive[right] = False
        # A binary edge belongs to at most two active tensors. Update only the
        # buckets touched by this contraction instead of rescanning every pair.
        for index in bit_indices(left_mask | right_mask):
            bucket = owners[index]
            bucket.discard(left)
            bucket.discard(right)
            if not bucket:
                del owners[index]
        for index in bit_indices(merged):
            owners.setdefault(index, set()).add(next_id)
        values.append(merged)
        sizes.append(merged.bit_count())
        alive.append(True)
        active.append(next_id)
        push_pairs(next_id)
        next_id += 1
    return tuple(path)
