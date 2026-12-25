"""Bounded path selection for the expensive end of a qubit contraction."""

from __future__ import annotations

from functools import lru_cache
from math import comb
from random import Random
from typing import TYPE_CHECKING, Any, cast

import torch

from ..models import TensorNetworkContractionPlan

Path = tuple[tuple[int, int], ...]
_WindowFeature = tuple[int, int, int, int, int]

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    SuffixLayer = tuple[
        NDArray[np.uint32],
        NDArray[np.uint32],
        NDArray[np.int64],
        NDArray[np.uint32],
        NDArray[np.int64],
    ]
else:
    try:
        import numpy as np
        from numpy.typing import NDArray
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        np = None
        NDArray = Any
    SuffixLayer = tuple[Any, ...]

# Exhaustive suffix DP grows as 3**window. Replay across random, brickwall and
# grid networks retains the useful improvements at 11 nodes while cutting the
# transition count to roughly one third of the previous 12-node window.
TAIL_DP_WINDOW = 11
_NUMPY_SUFFIX_MAX_SIZE = 16
_INT64_MAX = (1 << 63) - 1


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


@lru_cache(maxsize=4)
def _suffix_layers(size: int) -> tuple[SuffixLayer, ...]:
    """Cache vectorized split indices grouped by parent cardinality."""
    assert np is not None
    total = 1 << size
    cardinality = np.fromiter(
        (int(value).bit_count() for value in range(total)),
        dtype=np.uint8,
        count=total,
    )
    axes = np.arange(size, dtype=np.uint32)
    powers = np.left_shift(np.uint32(1), axes)
    layers: list[SuffixLayer] = []
    for count in range(2, size + 1):
        parents = np.flatnonzero(cardinality == count).astype(np.uint32)
        dense_full = (1 << count) - 1
        half = dense_full >> 1
        # Every retained split contains the highest relative bit and excludes
        # the full set, so the canonical order is a simple descending range.
        dense = np.arange(dense_full - 1, half, -1, dtype=np.uint32)
        if count == size:
            left = dense
        else:
            _, columns = np.nonzero((parents[:, None] >> axes) & 1)
            positions = columns.reshape(-1, count).astype(np.uint32)
            relative_axes = np.arange(count, dtype=np.uint32)
            flags = ((dense[:, None] >> relative_axes) & 1).astype(np.uint32)
            # Parent positions are distinct powers of two, so adding selected
            # powers is an exact bit scatter without carry.
            left = (flags @ powers[positions].T).T.reshape(-1)
        parent = np.repeat(parents, dense.size)
        right = parent ^ left
        offsets = np.arange(0, left.size, dense.size, dtype=np.int64)
        edge_ids = np.arange(left.size, dtype=np.int64)
        layers.append((left, right, offsets, parents, edge_ids))
    return tuple(layers)


def _subset_populations(masks: list[int], total: int) -> NDArray[np.int64]:
    """Count set axes for every subset after compacting sparse label bits."""
    assert np is not None
    all_axes = 0
    for mask in masks:
        all_axes |= mask
    bit_indices: dict[int, int] = {}
    remaining = all_axes
    while remaining:
        low = remaining & -remaining
        bit_indices[low] = len(bit_indices)
        remaining ^= low

    compact = np.zeros(1, dtype=np.uint64)
    for mask in masks:
        dense = 0
        remaining = mask
        while remaining:
            low = remaining & -remaining
            dense |= 1 << bit_indices[low]
            remaining ^= low
        compact = np.concatenate((compact, compact ^ np.uint64(dense)))
    count = getattr(np, "bitwise_count", None)
    if count is not None:
        return cast(
            NDArray[np.int64],
            count(compact).astype(np.int64, copy=False),
        )
    return np.fromiter(
        (int(value).bit_count() for value in compact.tolist()),
        dtype=np.int64,
        count=total,
    )


def _suffix_bounds(path: Path, live: list[int]) -> tuple[int, list[int], int, int]:
    """Apply the greedy prefix and measure the incumbent tail budgets."""
    cut = max(0, len(live) - TAIL_DP_WINDOW)
    masks = live.copy()
    for i, j in path[:cut]:
        masks.append(masks.pop(max(i, j)) ^ masks.pop(min(i, j)))
    original = masks.copy()
    peak = cost = 0
    for i, j in path[cut:]:
        a, b = original[i], original[j]
        size = 1 << (a ^ b).bit_count()
        peak = max(peak, size)
        cost += (1 << (a | b).bit_count()) + size
        merged = a ^ b
        original.pop(max(i, j))
        original.pop(min(i, j))
        original.append(merged)
    return cut, masks, peak, cost


def _optimal_suffix(path: Path, live: list[int]) -> Path:
    """Return the exact suffix path through vectorized subset DP.

    Split relaxations are evaluated in layers by parent cardinality. Packing
    each candidate with its split index preserves the original edge order for
    tied costs. Inputs whose costs or subset indices do not fit vectorized
    integer arithmetic use the reference Python implementation.
    """
    cut, masks, peak, cost = _suffix_bounds(path, live)
    size = len(masks)
    if size < 2:
        return path

    all_axes = 0
    for mask in masks:
        all_axes |= mask
    axis_count = all_axes.bit_count()
    sentinel = cost + 1
    max_layer_edges = max(
        comb(size, count) * ((1 << (count - 1)) - 1) for count in range(2, size + 1)
    )
    shift = max(1, (max_layer_edges - 1).bit_length())
    child_edge_mask = (1 << shift) - 1
    max_power = 1 << axis_count
    candidate_limit = 2 * sentinel + 2 * max_power
    packed_limit = (sentinel << shift) | child_edge_mask
    if (
        size > _NUMPY_SUFFIX_MAX_SIZE
        or candidate_limit > _INT64_MAX
        or packed_limit > _INT64_MAX
        or np is None
    ):
        return _optimal_suffix_python(path, live)

    total = 1 << size
    populations = _subset_populations(masks, total)
    self_cost = np.left_shift(np.int64(1), populations)
    scores = np.full(total, sentinel, dtype=np.int64)
    scores[0] = 0
    for index in range(size):
        scores[1 << index] = 0
    split = np.zeros(total, dtype=np.uint32)
    for left, right, offsets, parent_ids, edge_ids in _suffix_layers(size):
        group = left.size // parent_ids.size
        allowed = self_cost[parent_ids] <= peak
        allowed_count = int(np.count_nonzero(allowed))
        if allowed_count == 0:
            continue
        if allowed_count == parent_ids.size:
            selected_left = left
            selected_right = right
            selected_parents = parent_ids
            packed_edges = edge_ids
            selected_offsets = offsets
        else:
            selected_left = left.reshape(-1, group)[allowed].reshape(-1)
            selected_right = right.reshape(-1, group)[allowed].reshape(-1)
            selected_parents = parent_ids[allowed]
            packed_edges = np.arange(selected_left.size, dtype=np.int64)
            selected_offsets = np.arange(0, selected_left.size, group, dtype=np.int64)

        widths = (populations[selected_left] + populations[selected_right]).reshape(
            -1, group
        )
        widths += populations[selected_parents][:, None]
        widths >>= 1
        partial = (scores[selected_left] + scores[selected_right]).reshape(
            -1, group
        ) + np.left_shift(np.int64(1), widths)
        partial = partial.reshape(-1)
        np.minimum(partial, sentinel, out=partial)
        np.left_shift(partial, shift, out=partial)
        np.bitwise_or(partial, packed_edges, out=partial)
        minimum = np.minimum.reduceat(partial, selected_offsets)
        candidates = (minimum >> shift) + self_cost[selected_parents]
        improved = candidates < sentinel
        if np.any(improved):
            selected = selected_parents[improved]
            scores[selected] = candidates[improved]
            chosen_edges = minimum[improved] & child_edge_mask
            split[selected] = selected_left[chosen_edges]
    if int(scores[-1]) >= cost:
        return path

    active = [1 << i for i in range(len(masks))]
    result = list(path[:cut])
    split_list = split.tolist()

    def emit(subset: int) -> None:
        a = split_list[subset]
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


def _optimal_suffix_python(path: Path, live: list[int]) -> Path:
    """Reference suffix DP using Python integers for fallback cost ranges."""
    cut, masks, peak, cost = _suffix_bounds(path, live)
    total = 1 << len(masks)
    subset_masks = [0] * total
    populations = [0] * total
    powers = [
        1 << width for width in range(max(mask.bit_length() for mask in masks) + 1)
    ]
    sentinel = cost + 1
    scores = [sentinel] * total
    split = [0] * total
    scores[0] = 0
    for index in range(len(masks)):
        scores[1 << index] = 0
    for subset in range(1, total):
        bit = subset & -subset
        previous = subset ^ bit
        mask = subset_masks[previous] ^ masks[bit.bit_length() - 1]
        subset_masks[subset] = mask
        count = mask.bit_count()
        populations[subset] = count
        if previous == 0 or powers[count] > peak:
            continue
        size = powers[count]
        bound = sentinel - size
        first = (subset - 1) & subset
        half = subset >> 1
        while first > half:
            partial = scores[first] + scores[subset ^ first]
            if partial < bound:
                width = (populations[first] + populations[subset ^ first] + count) >> 1
                candidate = partial + powers[width]
                if candidate < bound:
                    bound = candidate
                    split[subset] = first
            first = (first - 1) & subset
        scores[subset] = bound + size
    if scores[-1] >= cost:
        return path

    active = [1 << i for i in range(len(masks))]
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


def _initial_edges(
    features: tuple[_WindowFeature, ...],
    bias: float,
    bonus: float,
) -> list[tuple[int, int, float]]:
    """Render connected pairs once for all three seeds."""
    return [
        (j, i, width - bonus * common - bias * largest)
        for j, i, width, common, largest in features
    ]


def _window_features(
    live: list[int],
) -> tuple[list[int], tuple[_WindowFeature, ...]]:
    """Precompute topology shared by all twelve candidates in this window."""
    sizes = [mask.bit_count() for mask in live]
    features: list[_WindowFeature] = []
    for i in range(len(live)):
        mask_i = live[i]
        size_i = sizes[i]
        for j in range(i):
            common = (mask_i & live[j]).bit_count()
            if common:
                size_j = sizes[j]
                width = size_i + size_j - 2 * common
                features.append((j, i, width, common, max(size_i, size_j)))
    return sizes, tuple(features)


def _candidate_pruned(
    live: list[int],
    window_sizes: list[int],
    initial_edges: list[tuple[int, int, float]],
    bias: float,
    bonus: float,
    seed: int,
    *,
    work_limit: int,
    writes_limit: int,
    peak_limit: int,
    baseline_score: int,
    best_score: int,
    random_streams: dict[int, tuple[list[float], Random]] | None = None,
) -> tuple[Path | None, int, int, int]:
    """Return a candidate only while its monotone lower bound can still win."""
    if random_streams is None:
        random_streams = {}
    stream = random_streams.get(seed)
    if stream is None:
        stream = random_streams[seed] = ([], Random(seed))
    draws, rng = stream
    draw = iter(draws).__next__
    position = 0
    active = list(range(len(live)))
    active_bits = (1 << len(live)) - 1
    masks = live.copy()
    sizes = window_sizes.copy()
    edges = list(initial_edges)
    pairs: list[tuple[int, int]] = []
    work = writes = high = 0
    remaining = len(active)
    next_node = remaining
    bit_count = int.bit_count
    while remaining > 1:
        best = float("inf")
        if edges:
            required = position + len(edges)
            if required > len(draws):
                extra = required - len(draws)
                # Every candidate applies the same 1.5 factor. Caching the
                # scaled draw preserves the exact binary64 product and value
                # order while avoiding repeated Random calls and multiplies.
                draws.extend(1.5 * rng.random() for _ in range(extra))
            for j, i, base in edges:
                score = base + draw()
                if score < best:
                    best = score
                    lo, hi = j, i
            position = required
            edges = [
                edge
                for edge in edges
                if edge[0] != lo and edge[1] != lo and edge[0] != hi and edge[1] != hi
            ]
        else:
            lo, hi = sorted(sorted(active, key=sizes.__getitem__)[:2])
        # New node ids are monotone, so the active list stays sorted and a
        # prefix popcount gives each node's position without list scans.
        lo_position = bit_count(active_bits & ((1 << lo) - 1))
        hi_position = bit_count(active_bits & ((1 << hi) - 1))
        pairs.append((lo_position, hi_position))
        del active[hi_position]
        del active[lo_position]
        active_bits ^= (1 << lo) | (1 << hi)
        mask_lo = masks[lo]
        mask_hi = masks[hi]
        merged = mask_lo ^ mask_hi
        masks.append(merged)
        size = bit_count(merged)
        sizes.append(size)
        output_elements = 1 << size
        work += 1 << bit_count(mask_lo | mask_hi)
        writes += output_elements
        if output_elements > high:
            high = output_elements
        if (
            high > peak_limit
            or writes > writes_limit
            or work > work_limit
            or baseline_score + work - work_limit + 2 * (writes - writes_limit)
            >= best_score
        ):
            return None, work, writes, high
        new_size = size
        for j in active:
            common = bit_count(merged & masks[j])
            if common:
                other_size = sizes[j]
                largest = new_size if new_size >= other_size else other_size
                edge_score = (
                    new_size + other_size - 2 * common - bonus * common - bias * largest
                )
                edges.append((j, next_node, edge_score))
        active.append(next_node)
        active_bits |= 1 << next_node
        next_node += 1
        remaining -= 1
    return tuple(pairs), work, writes, high


def _multistart(masks: list[int], baseline: Path) -> Path:
    """Preserve the bounded seeded portfolio while rejecting hopeless trials."""
    products, writes, peak = _cost(masks, baseline)
    if products < 2**24:
        return baseline
    # Two real components per intermediate. Keep the existing capture
    # estimate and peak as hard ceilings. This score is a ranking heuristic.
    original = products + 2 * writes
    admission_limit = 9 * original // 10
    # Candidates at or above this bound cannot satisfy the 10% admission rule
    # below. Starting from the admission bound keeps the same monotone prune
    # for candidates that can still win, while skipping trials that can only
    # lower ``best`` above the final acceptance threshold.
    best = admission_limit + 1
    result = baseline
    random_streams: dict[int, tuple[list[float], Random]] = {}
    for count in (22, 28, 36):
        cut = len(masks) - count
        if cut < 0:
            continue
        live = masks.copy()
        for i, j in baseline[:cut]:
            live.append(live.pop(max(i, j)) ^ live.pop(min(i, j)))
        old_products, old_writes, _ = _cost(live, baseline[cut:])
        window_sizes, features = _window_features(live)
        for bias in (0.9, 1.1):
            for bonus in (0.5, 0.0):
                initial_edges = _initial_edges(features, bias, bonus)
                for seed in (1, 2, 3):
                    candidate, work, size, _high = _candidate_pruned(
                        live,
                        window_sizes,
                        initial_edges,
                        bias,
                        bonus,
                        seed,
                        work_limit=old_products,
                        writes_limit=old_writes,
                        peak_limit=peak,
                        baseline_score=original,
                        best_score=best,
                        random_streams=random_streams,
                    )
                    if candidate is None:
                        continue
                    score = original + work - old_products + 2 * (size - old_writes)
                    if score < best:
                        best = score
                        result = baseline[:cut] + candidate
    return result if best <= admission_limit else baseline
