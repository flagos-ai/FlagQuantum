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
    _refine_masks_with_cost,
)

Path = tuple[tuple[int, int], ...]
HeapEntry = tuple[int, int, int, int, int]

# A fixed seed count makes planning deterministic and bounds work independently
# of wall-clock jitter. H800 replay first showed a gain at W16, where the peak
# intermediate contains 2**16 elements.
BINARY_SEARCH_TRIALS = 64
# Most searches either improve quickly or never replace the incumbent. Stop
# after this many complete trials only when the incumbent still wins; an early
# improvement always continues through the full deterministic budget.
BINARY_SEARCH_EARLY_STOP_TRIALS = 24
BINARY_SEARCH_POOL_SIZE = 4
# Tree rotation makes a cheap quality estimate for every randomized seed. Only
# the strongest estimates need the more expensive exact suffix DP.
BINARY_SEARCH_SUFFIX_CANDIDATES = 4
MIN_BINARY_SEARCH_PEAK_ELEMENTS = 1 << 16
_DEFAULT_PATH_COST = _path_cost
_DEFAULT_REFINE_MASKS = _refine_masks


@dataclass(frozen=True, slots=True)
class _BinarySearchState:
    """Immutable initial graph state shared by the deterministic seed trials."""

    owner0: tuple[int, ...]
    owner1: tuple[int, ...]
    sizes: tuple[int, ...]
    heap: tuple[HeapEntry, ...]
    node_bits: tuple[int, ...]
    below: tuple[int, ...]
    powers: tuple[int, ...]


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

    start = 0
    while start < BINARY_SEARCH_TRIALS:
        stop = BINARY_SEARCH_TRIALS
        if start == 0 and 0 < BINARY_SEARCH_EARLY_STOP_TRIALS < BINARY_SEARCH_TRIALS:
            stop = BINARY_SEARCH_EARLY_STOP_TRIALS
        for seed in range(start, stop):
            if _randomized_binary_path is _DEFAULT_RANDOMIZED_BINARY_PATH:
                raw, raw_cost = _randomized_binary_path_with_cost(
                    masks,
                    seed=seed,
                    pool_size=BINARY_SEARCH_POOL_SIZE,
                    initial_state=initial_state,
                )
            else:
                raw = _randomized_binary_path(
                    masks,
                    seed=seed,
                    pool_size=BINARY_SEARCH_POOL_SIZE,
                    initial_state=initial_state,
                )
                raw_cost = _path_cost(masks, raw)
            if raw_cost[2] >= MIN_ROTATION_PEAK_ELEMENTS:
                if (
                    _refine_masks is _DEFAULT_REFINE_MASKS
                    and _path_cost is _DEFAULT_PATH_COST
                ):
                    refined, _, refined_cost = _refine_masks_with_cost(
                        masks, raw, raw_cost
                    )
                else:
                    refined, _ = _refine_masks(masks, raw, raw_cost)
                    refined_cost = _path_cost(masks, refined)
            else:
                refined = raw
                refined_cost = raw_cost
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

        if stop < BINARY_SEARCH_TRIALS and raw_best != incumbent:
            # A raw-tree improvement already guarantees full-budget
            # continuation, so its suffix ranking can wait for the final pass.
            start = stop
            continue
        best, best_cost = _finish_binary_search(
            masks,
            incumbent,
            incumbent_cost,
            raw_best,
            raw_best_cost,
            seen,
            suffix_candidates,
        )
        if best == incumbent or stop == BINARY_SEARCH_TRIALS:
            return best, best != incumbent
        start = stop
    return incumbent, False


def _finish_binary_search(
    masks: tuple[int, ...],
    incumbent: Path,
    incumbent_cost: tuple[int, int, int],
    raw_best: Path,
    raw_best_cost: tuple[int, int, int],
    raw_seen: set[Path],
    suffix_candidates: list[tuple[tuple[int, int, int, int], int, Path]],
) -> tuple[Path, tuple[int, int, int]]:
    """Rank and refine candidates accumulated by the deterministic trials."""
    suffix_candidates.sort()
    best = incumbent
    best_cost = incumbent_cost
    seen = set(raw_seen)
    # Reuse the bounded suffix DP without paying for the incumbent-only
    # multistart portfolio or repeating suffix DP for every randomized seed.
    for _, _, raw in suffix_candidates[:BINARY_SEARCH_SUFFIX_CANDIDATES]:
        tail, _ = _select_search_masks(masks, raw)
        tail_cost = _path_cost(masks, tail)
        if tail_cost[2] >= MIN_ROTATION_PEAK_ELEMENTS:
            if (
                _refine_masks is _DEFAULT_REFINE_MASKS
                and _path_cost is _DEFAULT_PATH_COST
            ):
                refined, _, cost = _refine_masks_with_cost(masks, tail, tail_cost)
            else:
                refined, _ = _refine_masks(masks, tail, tail_cost)
                cost = _path_cost(masks, refined)
        else:
            refined = tail
            cost = tail_cost
        if refined in seen:
            continue
        seen.add(refined)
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
    return best, best_cost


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

    powers = tuple(1 << index for index in range(max(max_bits, 2 * n - 1) + 1))
    node_bits = powers[: 2 * n - 1]
    return _BinarySearchState(
        tuple(owner0),
        tuple(owner1),
        tuple(sizes),
        tuple(heap),
        node_bits,
        tuple(value - 1 for value in node_bits),
        powers,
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
    path, _ = _randomized_binary_path_with_cost(
        masks,
        seed=seed,
        pool_size=pool_size,
        initial_state=initial_state,
    )
    return path


_DEFAULT_RANDOMIZED_BINARY_PATH = _randomized_binary_path


def _randomized_binary_path_with_cost(
    masks: tuple[int, ...],
    *,
    seed: int,
    pool_size: int,
    initial_state: _BinarySearchState | None = None,
) -> tuple[Path, tuple[int, int, int]]:
    """Return a randomized greedy path together with its exact metrics."""
    if pool_size < 1:
        raise ValueError("pool_size must be positive")
    if len(masks) < 2:
        return (), (0, 0, 0)
    if initial_state is None:
        initial_state = _prepare_binary_search(masks)
    rng = Random(seed)
    random = rng.random
    heappop = heapq.heappop
    heappush = heapq.heappush
    n = len(masks)
    node_count = 2 * n - 1
    values = list(masks) + [0] * (n - 1)
    node_bits = initial_state.node_bits
    below = initial_state.below
    powers = initial_state.powers
    sizes = list(initial_state.sizes) + [0] * (n - 1)
    alive = [True] * node_count
    owner0 = list(initial_state.owner0)
    owner1 = list(initial_state.owner1)
    heap = list(initial_state.heap)
    smallest: list[tuple[int, int]] | None = None
    # Live node IDs grow monotonically, so a bitset maps one to its current
    # pair position by counting surviving lower IDs in a single C-level op.
    live_nodes = (1 << n) - 1
    seen = [0] * (2 * n - 1)
    stamp = 0

    path: list[tuple[int, int]] = []
    next_id = n
    active_count = n
    products = writes = peak = 0
    while active_count > 1:
        valid: list[tuple[int, int, int, int, int]] = []
        while heap:
            entry = heappop(heap)
            left = entry[3]
            right = entry[4]
            if alive[left] and alive[right]:
                valid.append(entry)
                if len(valid) == pool_size:
                    break
        if valid:
            choices = len(valid)
            rank = min(choices - 1, int(random() ** 2 * choices))
            entry = valid[rank]
            new_size = entry[1]
            union_size = entry[2]
            left = entry[3]
            right = entry[4]
            valid.pop(rank)
            for unused in valid:
                heappush(heap, unused)
        else:
            if smallest is None:
                # Pair candidates normally cover the whole contraction. Only
                # disconnected graphs need the bond-count fallback, so defer
                # building and maintaining that second heap until it is used.
                smallest = [
                    (sizes[node_id], node_id)
                    for node_id in range(next_id)
                    if alive[node_id]
                ]
                heapq.heapify(smallest)
            chosen: list[int] = []
            while len(chosen) < 2:
                _, node_id = heappop(smallest)
                if alive[node_id]:
                    chosen.append(node_id)
            left = chosen[0]
            right = chosen[1]
            if right < left:
                left, right = right, left
            union_size = (values[left] | values[right]).bit_count()
        left_pos = (live_nodes & below[left]).bit_count()
        right_pos = (live_nodes & below[right]).bit_count()
        if right_pos < left_pos:
            left_pos, right_pos = right_pos, left_pos
        path.append((left_pos, right_pos))
        merged = values[left] ^ values[right]
        if not valid:
            new_size = merged.bit_count()
        products += powers[union_size]
        written = powers[new_size]
        writes += written
        if written > peak:
            peak = written
        alive[left] = False
        alive[right] = False
        live_nodes &= ~(node_bits[left] | node_bits[right])
        live_nodes |= node_bits[next_id]

        # Update bond owners and collect live neighbours in one pass over the
        # merged mask. A binary bond has at most two owners, so no second scan
        # of the contracted tensors is needed.
        neighbors: list[int] = []
        stamp += 1
        remaining = merged
        while remaining:
            index = (remaining & -remaining).bit_length() - 1
            remaining &= remaining - 1
            first = owner0[index]
            second = owner1[index]
            if first == left or first == right:
                if second == left or second == right:
                    owner0[index] = -1
                    owner1[index] = -1
                elif second < 0:
                    owner0[index] = next_id
                    owner1[index] = -1
                else:
                    owner0[index] = second
                    owner1[index] = next_id
                    if seen[second] != stamp:
                        seen[second] = stamp
                        neighbors.append(second)
            elif second == left or second == right:
                owner0[index] = first
                owner1[index] = next_id
                if seen[first] != stamp:
                    seen[first] = stamp
                    neighbors.append(first)
            else:
                raise ValueError("randomized binary search requires binary bonds")

        values[next_id] = merged
        sizes[next_id] = new_size
        if smallest is not None:
            heappush(smallest, (new_size, next_id))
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
    return tuple(path), (products, writes, peak)
