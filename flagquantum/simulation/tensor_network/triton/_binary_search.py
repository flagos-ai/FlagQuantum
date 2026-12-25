"""Dependency-free binary path search core and optional worker protocol."""

from __future__ import annotations

import _thread
import heapq
import pickle
import sys
from bisect import insort_right
from functools import lru_cache
from random import Random

# Worker processes execute this module directly and only need the search core.
# Parent-only imports stay out of their cold startup path.
if __name__ != "__main__":
    import atexit
    import os
    import select
    import subprocess
    from pathlib import Path as _FilePath

DEFAULT_ROTATION_WRITE_WEIGHT = 2


MIN_ROTATION_PEAK_ELEMENTS = 1 << 10


@lru_cache(maxsize=16)
def _powers_of_two(max_bits: int) -> tuple[int, ...]:
    """Return a shared lookup table of element counts for small bit widths."""
    return tuple(1 << index for index in range(max_bits + 1))


@lru_cache(maxsize=16)
def _below_powers(max_index: int) -> tuple[int, ...]:
    """Return masks selecting every node ID below a given index."""
    return tuple((1 << index) - 1 for index in range(max_index + 1))


def _refine_masks_with_cost(
    masks: tuple[int, ...],
    path: Path,
    original: tuple[int, int, int] | None = None,
    write_weight: int = DEFAULT_ROTATION_WRITE_WEIGHT,
) -> tuple[Path, bool, tuple[int, int, int]]:
    """Refine binary masks and return the exact metrics of the selected path."""
    from typing import cast

    if original is None:
        original = _path_cost(masks, path)
    refined, cost = cast(
        tuple[Path, tuple[int, int, int]],
        _refine_cached(masks, path, int(write_weight), with_cost=True),
    )
    if refined != path and cost[2] <= original[2] and cost[1] <= original[1]:
        return refined, True, cost

    # A write-heavier candidate is never adopted. Retry a few more
    # write-sensitive Pareto weights before giving up on refinement.
    if int(write_weight) == DEFAULT_ROTATION_WRITE_WEIGHT:
        for fallback in (4, 8):
            refined, cost = cast(
                tuple[Path, tuple[int, int, int]],
                _refine_cached(masks, path, fallback, with_cost=True),
            )
            products, writes, peak = cost
            if (
                refined != path
                and peak <= original[2]
                and writes <= original[1]
                and products <= original[0]
            ):
                return refined, True, cost
    return path, False, original


def _refine_masks(
    masks: tuple[int, ...],
    path: Path,
    original: tuple[int, int, int] | None = None,
    write_weight: int = DEFAULT_ROTATION_WRITE_WEIGHT,
) -> tuple[Path, bool]:
    """Refine already validated binary masks while preserving their peak."""
    refined, changed, _ = _refine_masks_with_cost(masks, path, original, write_weight)
    return refined, changed


@lru_cache(maxsize=64)
def _refine_cached(
    masks: tuple[int, ...],
    path: Path,
    write_weight: int,
    *,
    with_cost: bool = False,
) -> Path | tuple[Path, tuple[int, int, int]]:
    """Cache only immutable topology and pair indices, never tensors or plans."""
    n = len(masks)
    node_count = n + len(path)
    max_bits = max((mask.bit_length() for mask in masks), default=0)
    max_index = max(max_bits, node_count - 1)
    powers = _powers_of_two(max_index)
    node_bits = powers[:node_count]
    below = _below_powers(node_count - 1)
    node_masks = list(masks) + [0] * (node_count - n)
    node_sizes = [powers[mask.bit_count()] for mask in masks] + [0] * (node_count - n)
    node_costs = [0] * node_count
    left_child = [-1] * node_count
    right_child = [-1] * node_count
    node_parent = [-1] * node_count
    # Every node is visited during the first pass. Later passes traverse only
    # the ancestors and replacement subtrees marked by the preceding pass.
    pending_token = [1] * node_count
    dirty = [True] * node_count
    live = list(range(n))
    next_node = n
    original_products = original_writes = 0
    peak_limit = 1
    for left_index, right_index in path:
        left = live[left_index]
        right = live[right_index]
        merged = next_node
        next_node += 1
        merged_mask = node_masks[left] ^ node_masks[right]
        merged_size = powers[merged_mask.bit_count()]
        merged_cost = powers[(node_masks[left] | node_masks[right]).bit_count()]
        node_masks[merged] = merged_mask
        node_sizes[merged] = merged_size
        node_costs[merged] = merged_cost
        left_child[merged] = left
        right_child[merged] = right
        node_parent[left] = merged
        node_parent[right] = merged
        if left_index < right_index:
            live.pop(right_index)
            live.pop(left_index)
        else:
            live.pop(left_index)
            live.pop(right_index)
        live.append(merged)
        original_products += merged_cost
        original_writes += merged_size
        if merged_size > peak_limit:
            peak_limit = merged_size
    if len(live) != 1:
        raise ValueError("path did not reduce the network to one tensor")
    root = live[0]
    products = original_products
    writes = original_writes

    changed = True
    passes = 0
    while changed and passes < 32:
        changed = False
        passes += 1
        token = passes
        next_token = passes + 1
        order: list[int] = []
        stack = [root]
        while stack:
            node = stack.pop()
            if node < 0:
                order.append(~node)
                continue
            left = left_child[node]
            if left < 0:
                continue
            stack.append(~node)
            right = right_child[node]
            if pending_token[right] == token:
                stack.append(right)
            if pending_token[left] == token:
                stack.append(left)

        for parent in order:
            x = left_child[parent]
            y = right_child[parent]
            if not dirty[parent]:
                continue
            parent_cost = node_costs[parent]
            x_left = left_child[x]
            y_left = left_child[y]
            if x_left < 0 and y_left < 0:
                dirty[parent] = False
                continue
            x_root_cost = 0 if x_left < 0 else node_costs[x]
            y_root_cost = 0 if y_left < 0 else node_costs[y]
            x_size = node_sizes[x]
            y_size = node_sizes[y]
            best_delta = 0
            best: tuple[int, ...] | None = None
            if x_left >= 0:
                x_right = right_child[x]
                mx_left = node_masks[x_left]
                mx_right = node_masks[x_right]
                my = node_masks[y]
                first_mask = mx_left ^ my
                first_size = powers[first_mask.bit_count()]
                if first_size <= peak_limit:
                    first_cost = powers[(mx_left | my).bit_count()]
                    new_parent_cost = powers[(first_mask | mx_right).bit_count()]
                    delta = new_parent_cost - parent_cost + first_cost - x_root_cost
                    delta_writes = first_size - x_size
                    objective_delta = delta + write_weight * delta_writes
                    if objective_delta < best_delta:
                        best_delta = objective_delta
                        best = (
                            x_left,
                            y,
                            x_right,
                            first_mask,
                            first_size,
                            first_cost,
                            new_parent_cost,
                            delta,
                            delta_writes,
                        )
                first_mask = mx_right ^ my
                first_size = powers[first_mask.bit_count()]
                if first_size <= peak_limit:
                    first_cost = powers[(mx_right | my).bit_count()]
                    new_parent_cost = powers[(first_mask | mx_left).bit_count()]
                    delta = new_parent_cost - parent_cost + first_cost - x_root_cost
                    delta_writes = first_size - x_size
                    objective_delta = delta + write_weight * delta_writes
                    if objective_delta < best_delta:
                        best_delta = objective_delta
                        best = (
                            x_right,
                            y,
                            x_left,
                            first_mask,
                            first_size,
                            first_cost,
                            new_parent_cost,
                            delta,
                            delta_writes,
                        )
            if y_left >= 0:
                y_right = right_child[y]
                my_left = node_masks[y_left]
                my_right = node_masks[y_right]
                mx = node_masks[x]
                first_mask = mx ^ my_left
                first_size = powers[first_mask.bit_count()]
                if first_size <= peak_limit:
                    first_cost = powers[(mx | my_left).bit_count()]
                    new_parent_cost = powers[(first_mask | my_right).bit_count()]
                    delta = new_parent_cost - parent_cost + first_cost - y_root_cost
                    delta_writes = first_size - y_size
                    objective_delta = delta + write_weight * delta_writes
                    if objective_delta < best_delta:
                        best_delta = objective_delta
                        best = (
                            x,
                            y_left,
                            y_right,
                            first_mask,
                            first_size,
                            first_cost,
                            new_parent_cost,
                            delta,
                            delta_writes,
                        )
                first_mask = mx ^ my_right
                first_size = powers[first_mask.bit_count()]
                if first_size <= peak_limit:
                    first_cost = powers[(mx | my_right).bit_count()]
                    new_parent_cost = powers[(first_mask | my_left).bit_count()]
                    delta = new_parent_cost - parent_cost + first_cost - y_root_cost
                    delta_writes = first_size - y_size
                    objective_delta = delta + write_weight * delta_writes
                    if objective_delta < best_delta:
                        best_delta = objective_delta
                        best = (
                            x,
                            y_right,
                            y_left,
                            first_mask,
                            first_size,
                            first_cost,
                            new_parent_cost,
                            delta,
                            delta_writes,
                        )
            if best is None:
                dirty[parent] = False
                continue
            (
                u,
                v,
                third,
                first_mask,
                first_size,
                first_cost,
                new_parent_cost,
                delta,
                delta_writes,
            ) = best
            merged = len(node_masks)
            node_masks.append(first_mask)
            node_sizes.append(first_size)
            node_costs.append(first_cost)
            left_child.append(u)
            right_child.append(v)
            node_parent.append(parent)
            pending_token.append(-1)
            dirty.append(True)
            node_parent[u] = merged
            node_parent[v] = merged
            node_parent[third] = parent
            left_child[parent] = merged
            right_child[parent] = third
            node_costs[parent] = new_parent_cost
            dirty[parent] = True
            parent_parent = node_parent[parent]
            if parent_parent >= 0:
                dirty[parent_parent] = True
            products += delta
            writes += delta_writes
            changed = True
            node = parent
            while node >= 0 and pending_token[node] != next_token:
                pending_token[node] = next_token
                node = node_parent[node]
            node = merged
            while node >= 0 and pending_token[node] != next_token:
                pending_token[node] = next_token
                node = node_parent[node]

    if products + write_weight * writes >= (
        original_products + write_weight * original_writes
    ):
        if with_cost:
            return path, (original_products, original_writes, peak_limit)
        return path

    # Replay the optimized tree as dynamic live-list positions.
    result: list[tuple[int, int]] = []
    values: list[int] = []
    live_tokens = (1 << len(masks)) - 1
    next_token = len(masks)
    final_products = final_writes = final_peak = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if node < 0:
            node = ~node
            final_products += node_costs[node]
            size = node_sizes[node]
            final_writes += size
            if size > final_peak:
                final_peak = size
            right = values.pop()
            left = values.pop()
            left_index = (live_tokens & below[left]).bit_count()
            right_index = (live_tokens & below[right]).bit_count()
            if right_index < left_index:
                left_index, right_index = right_index, left_index
            result.append((left_index, right_index))
            live_tokens &= ~(node_bits[left] | node_bits[right])
            live_tokens |= node_bits[next_token]
            values.append(next_token)
            next_token += 1
            continue
        left = left_child[node]
        if left < 0:
            values.append(node)
            continue
        stack.append(~node)
        stack.append(right_child[node])
        stack.append(left)
    if with_cost:
        return tuple(result), (final_products, final_writes, final_peak)
    return tuple(result)


@lru_cache(maxsize=256)
def _path_cost(masks: tuple[int, ...], path: Path) -> tuple[int, int, int]:
    live = list(masks)
    products = writes = peak = 0
    for left_index, right_index in path:
        left = live[left_index]
        right = live[right_index]
        merged = left ^ right
        products += 1 << (left | right).bit_count()
        size = 1 << merged.bit_count()
        writes += size
        if size > peak:
            peak = size
        live.pop(max(left_index, right_index))
        live.pop(min(left_index, right_index))
        live.append(merged)
    if len(live) != 1:
        raise ValueError("path did not reduce the network to one tensor")
    return products, writes, peak


Path = tuple[tuple[int, int], ...]


HeapEntry = tuple[int, int, int, int]
_SerializedSearchState = tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[HeapEntry, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
]


class _BinarySearchState:
    """Immutable initial graph state shared by the deterministic seed trials."""

    __slots__ = (
        "owner0",
        "owner1",
        "sizes",
        "heap",
        "node_bits",
        "below",
        "powers",
    )

    owner0: tuple[int, ...]
    owner1: tuple[int, ...]
    sizes: tuple[int, ...]
    # Initial pair candidates sorted in ascending priority order. Every trial
    # consumes its own copy through an advancing head cursor.
    heap: tuple[HeapEntry, ...]
    node_bits: tuple[int, ...]
    below: tuple[int, ...]
    powers: tuple[int, ...]

    def __init__(
        self,
        owner0: tuple[int, ...],
        owner1: tuple[int, ...],
        sizes: tuple[int, ...],
        heap: tuple[HeapEntry, ...],
        node_bits: tuple[int, ...],
        below: tuple[int, ...],
        powers: tuple[int, ...],
    ) -> None:
        self.owner0 = owner0
        self.owner1 = owner1
        self.sizes = sizes
        self.heap = heap
        self.node_bits = node_bits
        self.below = below
        self.powers = powers


_WorkerState = _BinarySearchState | _SerializedSearchState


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

    # Entries hold (-common_bits, output_elements, left, right). The union
    # size is recovered from the two operands and -common_bits when popped.
    candidates: list[HeapEntry] = []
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
            output = new_size + sizes[other] - common - common
            left, right = sorted((new_id, other))
            candidates.append((-common, output, left, right))
    candidates.sort()

    powers = tuple(1 << index for index in range(max(max_bits, 2 * n - 1) + 1))
    node_bits = powers[: 2 * n - 1]
    return _BinarySearchState(
        tuple(owner0),
        tuple(owner1),
        tuple(sizes),
        tuple(candidates),
        node_bits,
        tuple(value - 1 for value in node_bits),
        powers,
    )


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
    heapify = heapq.heapify
    heappop = heapq.heappop
    heappush = heapq.heappush
    insort = insort_right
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
    # Keep the remaining candidates in ascending order and consume them
    # through an advancing head cursor. Binary insertion into the C-level list
    # avoids heap sift comparisons on multi-field tuples, and dead entries are
    # skipped in place without shifting the live tail.
    heap = list(initial_state.heap)
    # Every initial pair is live, so the first window can be sliced directly.
    window = heap[:pool_size]
    window_len = len(window)
    head = window_len
    heap_len = len(heap)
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
        if window_len:
            rank = int(random() ** 2 * window_len)
            entry = window.pop(rank)
            window_len -= 1
            new_size = entry[1]
            left = entry[2]
            right = entry[3]
            union_size = sizes[left] + sizes[right] + entry[0]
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
                heapify(smallest)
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
        path.append((left_pos, right_pos))
        merged = values[left] ^ values[right]
        if window_len == 0:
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
        if window_len:
            window = [entry for entry in window if alive[entry[2]] and alive[entry[3]]]
            window_len = len(window)
        while window_len < pool_size and head < heap_len:
            entry = heap[head]
            head += 1
            candidate_left = entry[2]
            candidate_right = entry[3]
            if alive[candidate_left] and alive[candidate_right]:
                window.append(entry)
                window_len += 1

        # Update bond owners and collect live neighbours in one pass over the
        # merged mask. A binary bond has at most two owners, so no second scan
        # of the contracted tensors is needed.
        neighbors: list[int] = []
        stamp += 1
        remaining = merged
        while remaining:
            index = remaining.bit_length() - 1
            remaining -= powers[index]
            first = owner0[index]
            if first == left or first == right:
                second = owner1[index]
                if second < 0:
                    owner0[index] = next_id
                    owner1[index] = -1
                else:
                    owner0[index] = second
                    owner1[index] = next_id
                    if seen[second] != stamp:
                        seen[second] = stamp
                        neighbors.append(second)
            else:
                owner1[index] = next_id
                if seen[first] != stamp:
                    seen[first] = stamp
                    neighbors.append(first)

        values[next_id] = merged
        sizes[next_id] = new_size
        if smallest is not None:
            heappush(smallest, (new_size, next_id))
        for other in neighbors:
            common = (merged & values[other]).bit_count()
            candidate = (
                -common,
                new_size + sizes[other] - common - common,
                other,
                next_id,
            )
            if window_len < pool_size:
                insort(window, candidate)
                window_len += 1
            elif candidate < window[-1]:
                insort(heap, window.pop(), lo=head)
                heap_len += 1
                insort(window, candidate)
            else:
                insort(heap, candidate, lo=head)
                heap_len += 1
        next_id += 1
        active_count -= 1
    return tuple(path), (products, writes, peak)


# Worker processes execute this dependency-free module directly. Keeping the
# complete trial in a clean standard-library interpreter avoids inheriting a
# CUDA-initialized, multithreaded parent and avoids paying a PyTorch import in
# every worker.
def _trial_result(
    masks: tuple[int, ...],
    state: _BinarySearchState,
    seed: int,
    *,
    refine: bool,
    pool_size: int,
    min_rotation_peak_elements: int,
) -> tuple[
    int,
    Path,
    tuple[int, int, int],
    Path,
    tuple[int, int, int],
]:
    raw, raw_cost = _randomized_binary_path_with_cost(
        masks,
        seed=seed,
        pool_size=pool_size,
        initial_state=state,
    )
    if refine and raw_cost[2] >= min_rotation_peak_elements:
        refined, _, refined_cost = _refine_masks_with_cost(masks, raw, raw_cost)
    else:
        refined = raw
        refined_cost = raw_cost
    return seed, raw, raw_cost, refined, refined_cost


def _worker_trial_chunk(
    payload: tuple[
        tuple[int, ...],
        _WorkerState,
        tuple[int, ...],
        bool,
        int,
        int,
    ],
) -> list[
    tuple[
        int,
        Path,
        tuple[int, int, int],
        Path,
        tuple[int, int, int],
    ]
]:
    masks, raw_state, seeds, refine, pool_size, threshold = payload
    state = (
        raw_state
        if isinstance(raw_state, _BinarySearchState)
        else _BinarySearchState(*raw_state)
    )
    return [
        _trial_result(
            masks,
            state,
            seed,
            refine=refine,
            pool_size=pool_size,
            min_rotation_peak_elements=threshold,
        )
        for seed in seeds
    ]


def _serve_workers() -> None:
    """Serve state-cached pickle requests from the parent planner."""
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    # Announce that this worker is waiting for its first job. The parent
    # dispatches immediately without waiting for slower sibling processes.
    stdout.write(b"R")
    stdout.flush()
    masks: tuple[int, ...] | None = None
    state: _BinarySearchState | None = None
    generation = -1
    while True:
        try:
            message = pickle.load(stdin)
        except EOFError:
            return
        if message == "ready":
            result: object = "ready"
        elif message[0] == "state":
            _, new_generation, new_masks, raw_state = message
            masks = new_masks
            state = _BinarySearchState(*raw_state)
            generation = new_generation
            result = ("ack", generation)
        elif message[0] == "run_one":
            (
                _,
                run_generation,
                seed,
                refine,
                pool_size,
                threshold,
            ) = message
            if run_generation != generation or masks is None or state is None:
                result = (
                    "error",
                    "state generation mismatch",
                    run_generation,
                    generation,
                )
            else:
                result = _trial_result(
                    masks,
                    state,
                    seed,
                    refine=refine,
                    pool_size=pool_size,
                    min_rotation_peak_elements=threshold,
                )
        elif message[0] == "run":
            _, run_generation, seeds, refine, pool_size, threshold = message
            if run_generation != generation or masks is None or state is None:
                result = (
                    "error",
                    "state generation mismatch",
                    run_generation,
                    generation,
                )
            else:
                result = _worker_trial_chunk(
                    (
                        masks,
                        state,
                        seeds,
                        refine,
                        pool_size,
                        threshold,
                    )
                )
        else:
            result = ("error", "unknown request")
        pickle.dump(result, stdout, protocol=5)
        stdout.flush()


class _WorkerPoolError(RuntimeError):
    pass


class _WorkerPool:
    """Small persistent pool of clean, dependency-free worker processes."""

    def __init__(self, workers: int) -> None:
        self.processes: list[subprocess.Popen[bytes]] = []
        self._ready = False
        self._worker_ready = [False] * workers
        self._worker_generations = [-1] * workers
        self._generation = 0
        self._state_masks: tuple[int, ...] | None = None
        self._state: _SerializedSearchState | None = None
        self._state_blob: bytes | None = None
        self._state_send_count = 0
        self._run_send_count = 0
        try:
            command = [
                sys.executable,
                "-I",
                # Workers only use the standard library. Skipping site setup
                # removes interpreter startup work while preserving isolation.
                "-S",
                str(_FilePath(__file__).resolve()),
            ]
            for _ in range(workers):
                self.processes.append(
                    subprocess.Popen(
                        command,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                    )
                )
        except _WorkerPoolError:
            self.terminate()
            raise
        except (
            EOFError,
            OSError,
            ValueError,
            pickle.PickleError,
            subprocess.SubprocessError,
        ) as error:
            self.terminate()
            raise _WorkerPoolError("search worker failed handshake") from error
        except BaseException:
            self.terminate()
            raise

    def ready(self) -> None:
        """Finish worker handshakes after their imports had time to overlap."""
        try:
            while not all(self._worker_ready):
                pending = {
                    process.stdout.fileno(): index
                    for index, (process, is_ready) in enumerate(
                        zip(
                            self.processes,
                            self._worker_ready,
                            strict=True,
                        )
                    )
                    if not is_ready and process.stdout is not None
                }
                readable, _, _ = select.select(
                    tuple(pending),
                    (),
                    (),
                    None,
                )
                for descriptor in readable:
                    if os.read(descriptor, 1) != b"R":
                        raise _WorkerPoolError("search worker failed handshake")
                    self._worker_ready[pending[descriptor]] = True
        except _WorkerPoolError:
            raise
        except (
            EOFError,
            OSError,
            ValueError,
            pickle.PickleError,
            subprocess.SubprocessError,
        ) as error:
            raise _WorkerPoolError("search worker failed handshake") from error
        self._ready = True

    @staticmethod
    def _write_message(process: subprocess.Popen[bytes], blob: bytes) -> None:
        assert process.stdin is not None
        remaining = memoryview(blob)
        while remaining:
            written = process.stdin.write(remaining)
            if not written:
                raise _WorkerPoolError("search worker state write failed")
            remaining = remaining[written:]

    def map(
        self,
        payloads: tuple[
            tuple[
                tuple[int, ...],
                _SerializedSearchState,
                tuple[int, ...],
                bool,
                int,
                int,
            ],
            ...,
        ],
    ) -> list[
        tuple[
            int,
            Path,
            tuple[int, int, int],
            Path,
            tuple[int, int, int],
        ]
    ]:
        if not payloads:
            return []
        masks, state = payloads[0][0], payloads[0][1]
        for payload in payloads[1:]:
            if payload[0] is not masks or not self._same_state(payload[1], state):
                raise _WorkerPoolError("search worker batch mixed state")

        # Round-robin flattening restores the caller's original seed order
        # while turning the fixed chunks into one worker-local work queue.
        width = max(len(payload[2]) for payload in payloads)
        jobs = [
            (payload[2][offset], *payload[3:])
            for offset in range(width)
            for payload in payloads
            if offset < len(payload[2])
        ]
        if not jobs:
            return []

        send_state = self._state_masks is not masks or not self._same_state(
            state, self._state
        )
        if send_state:
            self._generation += 1
            self._state_send_count += 1
            cached_blob: bytes | None = pickle.dumps(
                ("state", self._generation, masks, state),
                protocol=5,
            )
        else:
            cached_blob = self._state_blob
        if cached_blob is None:
            raise _WorkerPoolError("search worker state cache is empty")
        state_blob = cached_blob
        generation = self._generation

        phases = [0] * len(self.processes)
        job_index = 0
        rows: list[
            tuple[
                int,
                Path,
                tuple[int, int, int],
                Path,
                tuple[int, int, int],
            ]
        ] = []

        def dispatch(index: int) -> None:
            nonlocal job_index
            if job_index >= len(jobs) or not self._worker_ready[index] or phases[index]:
                return
            process = self.processes[index]
            assert process.stdin is not None and process.stdout is not None
            seed, refine, pool_size, threshold = jobs[job_index]
            if self._worker_generations[index] != generation:
                self._write_message(process, state_blob)
                phases[index] = 1
            else:
                phases[index] = 2
            pickle.dump(
                (
                    "run_one",
                    generation,
                    seed,
                    refine,
                    pool_size,
                    threshold,
                ),
                process.stdin,
                protocol=5,
            )
            process.stdin.flush()
            self._worker_generations[index] = generation
            job_index += 1

        try:
            for index in range(len(self.processes)):
                dispatch(index)
            while job_index < len(jobs) or any(phase != 0 for phase in phases):
                monitored = [
                    index
                    for index, phase in enumerate(phases)
                    if phase != 0
                    or (job_index < len(jobs) and not self._worker_ready[index])
                ]
                if not monitored:
                    raise _WorkerPoolError("search worker dispatch stalled")
                descriptors = [
                    self.processes[index].stdout.fileno()  # type: ignore[union-attr]
                    for index in monitored
                ]
                readable, _, _ = select.select(descriptors, (), (), None)
                by_descriptor = dict(zip(descriptors, monitored, strict=True))
                for descriptor in readable:
                    index = by_descriptor[descriptor]
                    process = self.processes[index]
                    assert process.stdout is not None
                    phase = phases[index]
                    if not self._worker_ready[index]:
                        if os.read(descriptor, 1) != b"R":
                            raise _WorkerPoolError("search worker failed handshake")
                        self._worker_ready[index] = True
                        dispatch(index)
                    elif phase == 1:
                        ack = pickle.load(process.stdout)
                        if ack != ("ack", generation):
                            raise _WorkerPoolError(
                                f"search worker rejected state: {ack!r}"
                            )
                        phases[index] = 2
                    else:
                        result = pickle.load(process.stdout)
                        if (
                            isinstance(result, tuple)
                            and result
                            and result[0] == "error"
                        ):
                            raise _WorkerPoolError(f"search worker failed: {result!r}")
                        if not isinstance(result, tuple) or len(result) != 5:
                            raise _WorkerPoolError(
                                f"search worker returned malformed row: {result!r}"
                            )
                        rows.append(result)
                        phases[index] = 0
                        dispatch(index)

            # A worker that died before announcing readiness is noticed
            # without waiting for a healthy worker that is merely starting.
            if any(
                not is_ready and process.poll() is not None
                for process, is_ready in zip(
                    self.processes,
                    self._worker_ready,
                    strict=True,
                )
            ):
                raise _WorkerPoolError("search worker died during startup")
            self._run_send_count += 1
            self._state_masks = masks
            self._state = state
            self._state_blob = state_blob
            self._ready = True
            return rows
        except _WorkerPoolError:
            raise
        except (
            BrokenPipeError,
            EOFError,
            OSError,
            ValueError,
            pickle.PickleError,
            subprocess.SubprocessError,
        ) as error:
            raise _WorkerPoolError("search worker communication failed") from error

    @staticmethod
    def _same_state(
        left: _SerializedSearchState,
        right: _SerializedSearchState | None,
    ) -> bool:
        return (
            right is not None
            and len(left) == len(right)
            and all(first is second for first, second in zip(left, right, strict=True))
        )

    def close(self) -> None:
        for process in self.processes:
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
        for process in self.processes:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.terminate()
        for process in self.processes:
            if process.poll() is None:
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process.stdout is not None:
                process.stdout.close()

    def terminate(self) -> None:
        for process in self.processes:
            if process.poll() is None:
                process.terminate()
        for process in self.processes:
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if process.stdin is not None:
                process.stdin.close()
            if process.stdout is not None:
                process.stdout.close()

    def abandon_in_child(self) -> None:
        """Drop inherited pipe handles without stopping the parent's workers."""
        for process in self.processes:
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass


_WORKER_POOL_LOCK = _thread.allocate_lock()
_WORKER_POOL: _WorkerPool | None = None
_WORKER_POOL_WORKERS = 0
_WORKER_POOL_PID = 0


def _discard_worker_pool_locked() -> None:
    global _WORKER_POOL, _WORKER_POOL_WORKERS, _WORKER_POOL_PID
    pool = _WORKER_POOL
    owner_pid = _WORKER_POOL_PID
    _WORKER_POOL = None
    _WORKER_POOL_WORKERS = 0
    _WORKER_POOL_PID = 0
    if pool is not None:
        if os.getpid() == owner_pid:
            pool.close()
        else:
            pool.abandon_in_child()


def _close_worker_pool() -> None:
    with _WORKER_POOL_LOCK:
        _discard_worker_pool_locked()


def _reset_worker_pool_after_fork() -> None:
    global _WORKER_POOL_LOCK, _WORKER_POOL, _WORKER_POOL_WORKERS, _WORKER_POOL_PID
    pool = _WORKER_POOL
    _WORKER_POOL_LOCK = _thread.allocate_lock()
    _WORKER_POOL = None
    _WORKER_POOL_WORKERS = 0
    _WORKER_POOL_PID = 0
    if pool is not None:
        pool.abandon_in_child()


if __name__ != "__main__":
    atexit.register(_close_worker_pool)
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_reset_worker_pool_after_fork)


def _get_worker_pool_locked(workers: int) -> _WorkerPool:
    global _WORKER_POOL, _WORKER_POOL_WORKERS, _WORKER_POOL_PID
    if (
        _WORKER_POOL is None
        or workers != _WORKER_POOL_WORKERS
        or os.getpid() != _WORKER_POOL_PID
    ):
        if _WORKER_POOL is not None:
            _discard_worker_pool_locked()
        _WORKER_POOL = _WorkerPool(workers)
        _WORKER_POOL_WORKERS = workers
        _WORKER_POOL_PID = os.getpid()
    return _WORKER_POOL


def prewarm_worker_pool(workers: int) -> bool:
    """Start clean workers without blocking for their Python imports."""
    if workers <= 1:
        return False
    with _WORKER_POOL_LOCK:
        try:
            _get_worker_pool_locked(workers)
        except (OSError, subprocess.SubprocessError, _WorkerPoolError):
            _discard_worker_pool_locked()
            return False
    return True


def _prewarm_new_worker_pool(workers: int) -> _WorkerPool | None:
    """Start a fresh pool and return a token only when this call created it."""
    if workers <= 1:
        return None
    with _WORKER_POOL_LOCK:
        if (
            _WORKER_POOL is not None
            and workers == _WORKER_POOL_WORKERS
            and os.getpid() == _WORKER_POOL_PID
        ):
            return None
        try:
            pool = _get_worker_pool_locked(workers)
        except (OSError, subprocess.SubprocessError, _WorkerPoolError):
            _discard_worker_pool_locked()
            return None
        return pool


def _discard_prewarmed_worker_pool(pool: object) -> None:
    """Close a speculative pool only if it is still the active pool."""
    with _WORKER_POOL_LOCK:
        if _WORKER_POOL is pool:
            _discard_worker_pool_locked()


def run_parallel_trials(
    masks: tuple[int, ...],
    state: _BinarySearchState,
    seeds: tuple[int, ...],
    *,
    refine: bool,
    pool_size: int,
    min_rotation_peak_elements: int,
    workers: int,
) -> (
    list[
        tuple[
            int,
            Path,
            tuple[int, int, int],
            Path,
            tuple[int, int, int],
        ]
    ]
    | None
):
    """Evaluate deterministic seeds in clean workers, or return ``None``."""
    if workers <= 1 or len(seeds) < workers or not seeds:
        return None
    state_tuple = (
        state.owner0,
        state.owner1,
        state.sizes,
        state.heap,
        state.node_bits,
        state.below,
        state.powers,
    )
    chunks = tuple(seeds[index::workers] for index in range(workers))
    payloads = tuple(
        (
            masks,
            state_tuple,
            chunk,
            refine,
            pool_size,
            min_rotation_peak_elements,
        )
        for chunk in chunks
    )
    with _WORKER_POOL_LOCK:
        try:
            pool = _get_worker_pool_locked(workers)
            rows = pool.map(payloads)
        except (OSError, subprocess.SubprocessError, _WorkerPoolError):
            _discard_worker_pool_locked()
            return None
    rows.sort(key=lambda row: row[0])
    if tuple(row[0] for row in rows) != seeds:
        return None
    return rows


if __name__ == "__main__":
    _serve_workers()
