"""Exact controlled-gate cuts for wide scalar statevector circuits."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import torch

from ...kernels.triton.statevector.aot.catalog import WideArtifactKind

if TYPE_CHECKING:
    from ctypes import c_void_p


from flagquantum.core.ir.circuit import Instruction

from .cost import (
    CudaLaunchCosts,
    available_state_bytes,
    cuda_ampere_factor_costs,
    cuda_wide_matrix_costs,
)
from .dense import _can_precompose, _GateKey
from .layers import _operators, _parity_groups, _permutation_map

_MAX_CROSSINGS = 8
_FULL = 2


class _Step(NamedTuple):
    side: int
    bits: tuple[int, ...]
    offset: int
    branch: bool


class _Partition(NamedTuple):
    split: int
    # Logical qubit -> axis in the packed left/right state. Empty for identity.
    positions: tuple[int, ...] = ()
    limit: int = _MAX_CROSSINGS
    temporal: bool = False


@lru_cache(maxsize=64)
def _graph_partition(n: int, edges: tuple[tuple[int, int], ...]) -> _Partition | None:
    """Sweep balanced cuts of the weighted interaction graph, never all subsets."""
    widths = range(max(10, n - 16), min(n - 10, 16) + 1)
    if all(abs(a - b) == 1 for a, b in edges):
        counts = [0] * n
        for a, b in edges:
            counts[max(a, b)] += 1
        split = min(widths, key=lambda k: (counts[k], abs(n - 2 * k)))
        return _Partition(split) if all(counts[1:]) and counts[split] <= 11 else None

    best = minimum = None
    natural = tuple(range(n))
    for weight, mask in _balanced_masks(n, edges):
        packed = tuple(sorted(natural, key=lambda i: not mask & (1 << i)))
        score = (weight, packed != natural, abs(n - 2 * mask.bit_count()), packed)
        if minimum is None or score < minimum:
            minimum = score
            best = _Partition(
                mask.bit_count(),
                tuple(packed.index(i) for i in natural) if packed != natural else (),
            )
    return best


def _balanced_masks(
    n: int, edges: tuple[tuple[int, int], ...]
) -> Iterator[tuple[int, int]]:
    """Yield the crossing count and left-qubit mask of each promising cut."""
    yield from _window_masks(n, edges, (len(edges),))


def _window_masks(
    n: int, edges: tuple[tuple[int, int], ...], windows: tuple[int, ...]
) -> Iterator[tuple[int, int]]:
    """Grow all prefix graphs together, retaining window, seed and width order."""
    if not windows:
        return
    widths = range(max(10, n - 16), min(n - 10, 16) + 1)
    pairs = torch.tensor(edges[: max(windows)], dtype=torch.long, device="cpu").reshape(
        -1, 2
    )
    indices = pairs[:, 0] * n + pairs[:, 1]
    directed = torch.stack(
        [
            torch.bincount(indices[:end], minlength=n * n).reshape(n, n)
            for end in windows
        ]
    )
    adjacency = directed + directed.swapaxes(1, 2)
    degree = adjacency.sum(dim=2)
    # Keep natural and spectral orders alongside one cluster per seed.
    laplacian = -adjacency
    seeds = torch.arange(n, device="cpu")
    laplacian[:, seeds, seeds] += degree
    # Solve each window independently to preserve the single-window ordering.
    vectors = torch.stack(
        [torch.linalg.eigh(graph)[1][:, 1] for graph in laplacian.double()]
    )
    orders = torch.empty((len(windows), n + 2, 16), dtype=torch.long, device="cpu")
    orders[:, 0] = torch.arange(16, device="cpu")
    orders[:, 1] = torch.argsort(vectors, dim=1)[:, :16]
    clusters = orders[:, 2:]
    clusters[:, :, 0] = seeds
    batch = torch.arange(len(windows), device="cpu")[:, None]
    delta = torch.broadcast_to(degree[:, None, :], adjacency.shape).clone()
    sentinel = 4 * torch.tensor(windows, device="cpu")[:, None]
    for col in range(1, 16):
        last = clusters[:, :, col - 1]
        delta -= 2 * adjacency[batch, last]
        delta[batch, seeds, last] = sentinel
        clusters[:, :, col] = delta.argmin(dim=2)
    # Each new vertex adds its degree minus twice its edges to earlier vertices.
    weights = adjacency[
        batch[:, :, None, None], orders[:, :, :, None], orders[:, :, None, :]
    ]
    delta = degree[batch[:, :, None], orders] - 2 * torch.tril(weights, -1).sum(dim=3)
    columns = slice(widths.start - 1, widths.stop - 1)
    cuts = delta.cumsum(dim=2)[:, :, columns]
    valid = cuts <= 11
    if not valid.any():
        return
    masks = (1 << orders).cumsum(dim=2)[:, :, columns][valid]
    masks = torch.where((masks & (1 << (n - 1))) != 0, masks ^ ((1 << n) - 1), masks)
    yield from zip(cuts[valid].tolist(), masks.tolist(), strict=True)


@lru_cache(maxsize=64)
def _temporal_partition(
    n: int, edges: tuple[tuple[int, int], ...]
) -> _Partition | None:
    """Search early matching windows when a single graph cut is too expensive."""
    # The initial factors can only be built before the full state is entangled.
    # Search prefixes ending at matching boundaries, then follow dependencies
    # beyond each boundary rather than cutting all independent work there.
    seen = 0
    ends = []
    for i, (a, b) in enumerate(edges):
        mask = (1 << a) | (1 << b)
        if seen & mask:
            if seen.bit_count() < n - 4:
                if n > 27 or len({w for pair in edges for w in pair}) < n - 3:
                    return None
                # Sparse circuits have no layer boundary. Sample windows at
                # half-width intervals and score the full dependency cone.
                windows = range(n, min(len(edges), 3 * n) + 1, n // 2)
                return _score_windows(n, edges, tuple(windows), n // 2)
            ends.append(i)
            if len(ends) == 5:
                break
            seen = 0
        seen |= mask
    if len(ends) < 3:
        return None
    return _score_windows(n, edges, tuple(ends[1:]), n)


def _score_windows(
    n: int, edges: tuple[tuple[int, int], ...], windows: tuple[int, ...], minimum: int
) -> _Partition | None:
    """Price candidate cuts by the operations removed from full-state execution."""
    # Bit i denotes edge i. Build the transitive successors once, including
    # the edge itself, so every candidate can reuse the same dependency DAG.
    incident = [0] * n
    future = [0] * n
    cones = [0] * len(edges)
    for i in reversed(range(len(edges))):
        a, b = edges[i]
        bit = 1 << i
        incident[a] |= bit
        incident[b] |= bit
        future[a] = future[b] = cones[i] = bit | future[a] | future[b]

    def crossings(left: int) -> int:
        # Internal edges occur twice and cancel.
        result = 0
        while left:
            wire = left & -left
            result ^= incident[wire.bit_length() - 1]
            left ^= wire
        return result

    def blocked_count(pending: int) -> int:
        # Every crossing after the branch budget forces its successors
        # onto the full state. Skip roots already covered by an earlier cone.
        blocked = 0
        while pending:
            blocked |= cones[(pending & -pending).bit_length() - 1]
            pending &= ~blocked
        return blocked.bit_count()

    best = None
    maximum = float(minimum)
    candidates = set()
    for _, left in _window_masks(n, edges, windows):
        if left in candidates:
            continue
        candidates.add(left)
        pending = crossings(left)
        permutation = left != (1 << left.bit_count()) - 1
        # Allow one four-gate pass for permutation and one per 64 terms.
        base = len(edges) - 4 * permutation
        count = pending.bit_count()
        for _ in range(4):
            pending &= pending - 1
        for limit in range(4, _MAX_CROSSINGS + 1):
            saved = base - blocked_count(pending) - (1 << min(count, limit)) / 16
            if saved > maximum:
                maximum = saved
                best = (left, limit)
            if not pending:
                break
            pending &= pending - 1
    if best is None:
        return None
    left, limit = best
    packed = sorted(range(n), key=lambda i: not left & (1 << i))
    positions = (
        tuple(packed.index(i) for i in range(n)) if packed != list(range(n)) else ()
    )
    return _Partition(left.bit_count(), positions, limit, True)


@lru_cache(maxsize=32)
def _phase_prefix(
    n: int,
    qubits: tuple[tuple[int, ...], ...],
    groups: tuple[tuple[bool, tuple[int, ...]], ...],
) -> tuple[_Partition, int, tuple[int, ...]] | None:
    """Choose complete phase and mixer levels for compact evolution."""
    edges = tuple(w for w in qubits if len(w) == 2)
    partition = _graph_partition(n, edges)
    if partition is None:
        # A deep circuit can exceed the whole-program crossing budget
        # even when its first phase has a narrow cut.
        first = next(indices for phase, indices in groups if phase)
        partition = _graph_partition(n, tuple(qubits[i] for i in first))
        if partition is None:
            return None
    positions = partition.positions or tuple(range(n))
    split = partition.split
    # Every crossing doubles the number of product terms. Bound both
    # contraction rank and local traffic relative to full-state passes.
    crossings = passes = stop = 0
    selected = list(range(n))
    length = 0
    for j, (phase, indices) in enumerate(groups):
        if phase:
            for index in indices:
                a, b = qubits[index]
                crossings += (positions[a] < split) != (positions[b] < split)
            if crossings > partition.limit:
                break
            passes += 1
        else:
            passes += (len({qubits[i][0] for i in indices}) + 7) // 8
        selected.extend(n + i for i in indices)
        saved = passes - 1 - bool(partition.positions)
        if len(selected) * (1 << crossings) <= saved * (1 << min(split, n - split)):
            stop, length = j + 1, len(selected)
    if not stop:
        return None
    selected = selected[:length]
    return partition, stop, tuple(selected)


def _choose_split(instructions: tuple[Instruction, ...], n: int) -> _Partition | None:
    """Bound the number of product terms and the size of both local states."""
    minimum = 64 if n <= 27 else 128
    if not 23 <= n <= 30 or not minimum <= len(instructions) <= 1200:
        return None
    supported = ("cx", "cz", "rxx", "rzz", "cphase") if n <= 27 else ("cx", "cz", "rxx")
    edges = []
    needs_pair_evolution = False
    for item in instructions:
        if len(item.wires) == 2:
            if item.name not in supported:
                return None
            needs_pair_evolution |= item.name in ("cx", "rxx")
            a, b = item.wires
            edges.append((a, b))
    if n <= 27 and not needs_pair_evolution:
        if (
            len(edges) < n
            or {i.wires[0] for i in instructions[:n] if i.name == "h"} != set(range(n))
            or any(
                (len(i.wires) == 2 and i.name != "rzz") or not _can_precompose(i)
                for i in instructions
            )
        ):
            return None
        wires = tuple(i.wires for i in instructions[n:])
        groups = _parity_groups(n, wires)
        choice = _phase_prefix(n, wires, groups)
        # The ordinary executor uses the original order only when all
        # groups fit. Partial cuts need the graph's fused phase suffix.
        return choice[0] if choice is not None and choice[1] == len(groups) else None
    if n <= 27 and set(edges[0]).intersection(*edges[1:]):
        return None
    if len(edges) < (n if n <= 27 else 2 * n) or not all(
        _can_precompose(i) for i in instructions
    ):
        return None
    pairs = tuple(edges)
    if len(edges) >= 3 * n:
        static = _graph_partition(n, pairs)
        if static is not None:
            return static
    return _temporal_partition(n, pairs)


class _Layout(NamedTuple):
    steps: tuple[_Step, ...]
    size: int
    # Matrix references are gate indices. The final entry is the identity.
    unary: tuple[tuple[int, int], ...]
    pairs: tuple[tuple[int, int, int, int], ...]
    branches: tuple[tuple[int, int, int, int], ...]
    singles: tuple[tuple[int, int], ...]
    products: tuple[tuple[int, int, bool, bool], ...]


@lru_cache(maxsize=32)
def _layout(
    n: int, structure: tuple[tuple[str, tuple[int, ...]], ...], split: int, limit: int
) -> _Layout:
    """Compile dependency order and matrix destinations without parameter values."""
    levels = [0] * n
    buckets: list[list[_Step]] = [[]]
    identity = len(structure)
    pending = [identity] * n
    last_full: dict[int, _Step] = {}
    unary, pairs, branches, singles, products = [], [], [], [], []
    size = 0

    def emit(qubits: tuple[int, ...], branch: bool = False) -> int:
        nonlocal size
        level = max(levels[w] for w in qubits)
        side = _FULL if not split or level > limit else int(qubits[0] >= split)
        bits = tuple((n if side else split) - 1 - w for w in qubits)
        for w in qubits:
            levels[w] = level
            pending[w] = identity
        step = _Step(side, bits, size, branch)
        size += 2 if branch else 1
        if side == _FULL:
            prior = last_full.get(bits[0])
            if prior is not None and all(last_full.get(bit) is prior for bit in bits):
                products.append(
                    (
                        prior.offset,
                        step.offset,
                        len(bits) == 1,
                        bits[0] != prior.bits[0],
                    )
                )
                return step.offset
            if len(bits) == 2:
                for bit in bits:
                    last_full[bit] = step
        buckets[level].append(step)
        return step.offset

    for i, (_, wires) in enumerate(structure):
        if len(wires) == 1:
            wire = wires[0]
            if pending[wire] != identity:
                unary.append((i, pending[wire]))
            pending[wire] = i
            continue
        a, b = wires
        left, right = pending[a], pending[b]
        crossing = (a < split) != (b < split)
        if crossing and len(buckets) > limit:
            if len(buckets) == limit + 1:
                buckets.append([])
            levels[a] = levels[b] = limit + 1
            crossing = False
        if not crossing:
            pairs.append((i, left, right, emit(wires)))
            continue
        levels[a] = levels[b] = len(buckets)
        buckets.append([])
        offset = emit((a,), True)
        emit((b,), True)
        branches.append((i, left, right, offset))
    for w, index in enumerate(pending):
        if index != identity:
            singles.append((index, emit((w,))))
    return _Layout(
        tuple(step for bucket in buckets for step in bucket),
        size,
        tuple(unary),
        tuple(pairs),
        tuple(branches),
        tuple(singles),
        tuple(products),
    )


def _lower(
    n: int, word: tuple[_GateKey, ...], split: int, limit: int = _MAX_CROSSINGS
) -> tuple[tuple[_Step, ...], torch.Tensor]:
    """Bind fresh matrices to the cached schedule, including the no-cut case."""
    plan = _layout(n, tuple((g[0], g[1]) for g in word), split, limit)
    ops = _operators(word)
    identity = torch.eye(2, dtype=torch.complex128, device="cpu")
    ops.append(identity)
    for i, prev in plan.unary:
        ops[i] = ops[i] @ ops[prev]
    packed = torch.zeros((plan.size, 16), dtype=torch.complex128, device="cpu")
    matrices = packed.reshape(-1, 4, 4)
    if plan.pairs:
        gates, left_indices, right_indices, dest_indices = zip(*plan.pairs, strict=True)
        a = torch.stack([ops[i] for i in left_indices])
        b = torch.stack([ops[i] for i in right_indices])
        # Batched Kronecker products preserve the original operand order.
        local = a[:, :, None, :, None] * b[:, None, :, None, :]
        matrices[list(dest_indices)] = torch.stack(
            [ops[i] for i in gates]
        ) @ local.reshape(-1, 4, 4)
    small = packed[:, :4].reshape(-1, 2, 2)
    for i, left, right, dest in plan.branches:
        op = ops[i]
        if word[i][0] == "rxx":
            small[dest] = ops[left]
            small[dest + 1] = ops[left].flip(0)
            small[dest + 3] = op[:2, 2:] @ ops[right]
        else:
            small[dest, 0] = ops[left][0]
            small[dest + 1, 1] = ops[left][1]
            small[dest + 3] = op[2:, 2:] @ ops[right]
        small[dest + 2] = op[:2, :2] @ ops[right]
    for i, dest in plan.singles:
        small[dest] = ops[i]
    for dest, index, single, reverse in plan.products:
        update = matrices[index]
        if single:
            update = torch.kron(small[index], identity)
        if reverse:
            update = update.reshape(2, 2, 2, 2).permute(1, 0, 3, 2).reshape(4, 4)
        matrices[dest] = update @ matrices[dest]
    return plan.steps, packed.to(torch.complex64)


@lru_cache(maxsize=16)
def _permutation(positions: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return _permutation_map(positions).to(device)


@lru_cache(maxsize=4)
def _prepare(
    n: int, word: tuple[_GateKey, ...], partition: _Partition, device: torch.device
) -> tuple[tuple[_Step, ...], tuple[torch.Tensor, ...], torch.Tensor | None]:
    with torch.inference_mode(False), torch.no_grad():
        positions = partition.positions
        permutation = None
        if positions:
            word = tuple(
                (name, tuple(positions[w] for w in wires), params)
                for name, wires, params in word
            )
            permutation = _permutation(positions, device)
        steps, packed = _lower(n, word, partition.split, partition.limit)
        return steps, packed.to(device).unbind(), permutation


def _window_order(steps: tuple[_Step, ...]) -> tuple[_Step, ...]:
    """Build disjoint four-gate tiles from a rolling dependency frontier."""
    pending = list(steps)
    result = []
    while pending:
        # Only the first pending operation on each qubit can enter this tile.
        # Reserve at most one low address bit to keep quad loads coalesced.
        busy: set[int] = set()
        selected = []
        low = 0
        for i, step in enumerate(pending[:16]):
            ready = busy.isdisjoint(step.bits)
            busy.update(step.bits)
            if not ready or len(step.bits) != 2:
                continue
            count = sum(bit < 3 for bit in step.bits)
            if low + count > 1:
                continue
            selected.append(i)
            low += count
            if len(selected) == 4:
                break
        if len(selected) < 4 or selected[0] != 0:
            result.append(pending.pop(0))
        else:
            result.extend(pending[i] for i in selected)
            for i in reversed(selected):
                pending.pop(i)
    return tuple(result)


_Pass = tuple[WideArtifactKind, tuple[int, ...], tuple[int, ...]]


class _Frontier(NamedTuple):
    indegree: list[int]
    successors: list[list[int]]
    height: list[int]
    low: list[int]
    masks: list[int]
    bridges: list[list[tuple[int, int, int]]]


def _frontier(steps: tuple[_Step, ...]) -> _Frontier:
    """Compile dependency counts, qubit masks and bridge orientations once."""
    indegree = []
    last: dict[int, int] = {}
    successors: list[list[int]] = [[] for _ in steps]
    bridges: list[list[tuple[int, int, int]]] = [[] for _ in steps]
    masks = []
    for i, step in enumerate(steps):
        a = step.bits[0]
        b = step.bits[-1]
        masks.append((1 << a) | (1 << b))
        x, y = last.get(a), last.get(b)
        last[a] = last[b] = i
        if x is not None:
            successors[x].append(i)
        if y is not None and y != x:
            successors[y].append(i)
        indegree.append(int(x is not None) + int(y is not None and y != x))
        if (
            x is not None
            and y is not None
            and x != y
            and len(steps[x].bits) == len(steps[y].bits) == 2
        ):
            # Preserve connector operand order, indexed by the earlier parent.
            bridges[min(x, y)].append((x, y, i))
    height = [1] * len(steps)
    for i in reversed(range(len(steps))):
        for child in successors[i]:
            height[i] = max(height[i], 1 + height[child])
    low = [(mask & 7).bit_count() for mask in masks]
    return _Frontier(indegree, successors, height, low, masks, bridges)


def _ring_end(
    steps: tuple[_Step, ...],
    successors: list[list[int]],
    remaining: list[int],
    i: int,
    j: int,
    k: int,
) -> int | None:
    """Close AB, BC, CD only if both outside qubits feed DA directly."""
    for end in successors[k]:
        if remaining[end] == 2 and end in successors[i]:
            outside = set(steps[i].bits + steps[k].bits) - set(steps[j].bits)
            if set(steps[end].bits) == outside:
                return end
    return None


def _path_candidates(
    steps: tuple[_Step, ...],
    pairs: list[int],
    frontier: _Frontier,
    remaining: list[int],
    chain: bool,
    extended: bool,
) -> dict[str, tuple[int, ...]]:
    """Find the first eligible path for each active policy in priority order."""
    successors, masks = frontier.successors, frontier.masks
    paths: list[tuple[int, int, int, int, bool]] = []
    found: dict[str, tuple[int, ...]] = {}
    for i in pairs:
        for j in successors[i]:
            if remaining[j] != 1 or len(steps[j].bits) != 2:
                continue
            for k in successors[j]:
                if remaining[k] != 1 or len(steps[k].bits) != 2:
                    continue
                wires = masks[i] | masks[k]
                star = wires.bit_count() != 4
                if star:
                    if not extended:
                        continue
                    wires |= masks[j]
                    if wires.bit_count() != 4:
                        continue
                for u, v, w, previous, first_star in paths:
                    if previous & wires or ((previous | wires) & 7).bit_count() > 2:
                        continue
                    if star or first_star:
                        if extended:
                            # The mixed kernel expects the star first.
                            found["extended"] = (
                                (i, j, k, u, v, w)
                                if star and not first_star
                                else (u, v, w, i, j, k)
                            )
                            extended = False
                            if not chain:
                                return found
                        continue
                    group = (u, v, w, i, j, k)
                    if chain:
                        found["chain"] = group
                    if extended:
                        left = _ring_end(steps, successors, remaining, u, v, w)
                        right = _ring_end(steps, successors, remaining, i, j, k)
                        found["extended"] = (
                            (u, v, w, left, i, j, k, right)
                            if left is not None and right is not None
                            else group
                        )
                    return found
                paths.append((i, j, k, wires, star))
    return found


def _bridge_candidates(
    frontier: _Frontier,
    ready: set[int],
    pairs: list[int],
) -> tuple[list[int], tuple[int, ...]]:
    selected = []
    bridges = []
    low = frontier.low
    if len(pairs) >= 4:
        for i in pairs:
            for x, y, j in frontier.bridges[i]:
                if x in ready and y in ready:
                    bridges.append((x, y, j))
        for a, b, c in bridges:
            for d, e, f in bridges:
                if a in (d, e) or b in (d, e):
                    continue
                if low[a] + low[b] + low[d] + low[e] <= 2:
                    selected = [a, b, d, e, c, f]
                    break
            if selected:
                break
    return selected, bridges[0][:2] if bridges else ()


def _disjoint_group(pairs: list[int], low: list[int], ready: set[int]) -> list[int]:
    selected = []
    nlow = 0
    for i in pairs:
        if low[i] + nlow <= 1:
            selected.append(i)
            nlow += low[i]
            if len(selected) == 4:
                return selected
    return pairs[:3] or [min(ready)]


def _priced_pass(
    group: tuple[_Step, ...], costs: CudaLaunchCosts
) -> tuple[float, _Pass]:
    bits = tuple(b for step in group for b in step.bits)
    kind: WideArtifactKind
    size = len(group)
    low = sum(b < 3 for b in bits[:8])
    if size == 8 or (size == 6 and len(set(bits[:8])) < 8):
        if size == 8:
            kind, timings = "factor-ring", costs.factor_ring
        elif set(bits[:2]).isdisjoint(bits[4:6]):
            kind, timings = "factor-chain", costs.factor_chain
        elif set(bits[6:8]).isdisjoint(bits[10:]):
            kind, timings = "factor-mixed", costs.factor_mixed
        else:
            kind, timings = "factor-star", costs.factor_star
        price = timings[sum(b < 3 for b in set(bits))]
    elif size == 6:
        kind = "factor-bridge"
        price = costs.factor_bridge[low]
    elif size == 4:
        kind = "factor-quad"
        price = costs.factor_quad[low]
    elif size in (2, 3):
        kind = "factor-pair" if size == 2 else "factor-triple"
        consecutive = 0
        while consecutive in bits:
            consecutive += 1
        timings = costs.factor_pair if size == 2 else costs.factor_triple
        price = timings[consecutive] if consecutive < len(timings) else float("inf")
    elif len(bits) == 2:
        kind = "matrix2" if low else "grouped-matrix"
        price = costs.matrix_2q[low]
    else:
        kind = "matrix1"
        price = costs.matrix_1q[low]
    return price, (kind, tuple(s.offset for s in group), bits)


_REQUIRED = {
    "greedy": ("factor-bridge",),
    "reserve": ("factor-bridge",),
    "chain": ("factor-chain",),
    "extended": ("factor-star", "factor-mixed", "factor-ring"),
}


def _tile_choices(
    steps: tuple[_Step, ...],
    frontier: _Frontier,
    ready: set[int],
    remaining: list[int],
    active: tuple[str, ...],
) -> dict[tuple[int, ...], list[str]]:
    """Group policies choosing the same tile so they share the next frontier."""
    height, low = frontier.height, frontier.low
    pairs = sorted(
        (i for i in ready if len(steps[i].bits) == 2), key=lambda i: (-height[i], i)
    )
    choices = {}
    default: tuple[int, ...] = ()
    if len(pairs) >= 2 and ("chain" in active or "extended" in active):
        choices = _path_candidates(
            steps, pairs, frontier, remaining, "chain" in active, "extended" in active
        )
    if len(choices) < len(active):
        bridge, keep = _bridge_candidates(frontier, ready, pairs)
        default = tuple(bridge or _disjoint_group(pairs, low, ready))
        if "reserve" in active and not bridge:
            # Keep a lone bridge available until another path becomes ready.
            pairs.sort(key=lambda i: (i in keep, -height[i], -low[i]))
            choices["reserve"] = tuple(_disjoint_group(pairs, low, ready))
    branches: dict[tuple[int, ...], list[str]] = {}
    for policy in active:
        selected = choices.get(policy, default)
        branches.setdefault(selected, []).append(policy)
    return branches


def _fusion_plans(
    steps: tuple[_Step, ...],
    costs: CudaLaunchCosts,
    policies: tuple[str, ...],
    limit: float = 0.0,
) -> dict[str, tuple[float, tuple[_Pass, ...]]]:
    """Search shared prefixes. Each fork splits the finite set of policies."""
    frontier = _frontier(steps)
    successors = frontier.successors
    results: dict[str, tuple[float, tuple[_Pass, ...]]] = {}
    ready = {i for i, p in enumerate(frontier.indegree) if not p}
    pending: list[tuple[tuple[str, ...], set[int], list[int], float, list[_Pass]]] = [
        (policies, ready, frontier.indegree.copy(), 0.0, [])
    ]
    while pending:
        active, ready, remaining, price, plan = pending.pop()
        # The first policy has priority over the two retry strategies.
        if (
            "greedy" in results
            and results["greedy"][0] < limit
            and any(k == "factor-bridge" for k, _, _ in results["greedy"][1])
        ):
            if "extended" not in active:
                continue
            active = ("extended",)
        while ready:
            branches = _tile_choices(steps, frontier, ready, remaining, active)
            # Visit the highest-priority branch first. Only divergent prefixes
            # need copies of the readiness counters and the partial schedule.
            for selected, group in reversed(branches.items()):
                first = group[0] == active[0]
                dst = ready if first else ready.copy()
                counts = remaining if first else remaining.copy()
                for i in selected:
                    dst.remove(i)
                    for j in successors[i]:
                        counts[j] -= 1
                        if not counts[j]:
                            dst.add(j)
                cost, item = _priced_pass(tuple(steps[i] for i in selected), costs)
                if first:
                    active = tuple(group)
                    plan.append(item)
                    price += cost
                else:
                    pending.append(
                        (tuple(group), dst, counts, price + cost, plan + [item])
                    )
        result = price, tuple(plan)
        for policy in active:
            results[policy] = result
    return results


def _suffix(
    steps: tuple[_Step, ...], n: int, device: torch.device
) -> tuple[_Pass, ...] | None:
    from ...kernels.triton.statevector import runtime_tile_aot as aot

    baseline, alternatives = _suffix_choices(steps, n, device)
    for candidate in alternatives:
        kinds: tuple[WideArtifactKind, ...] = tuple(
            dict.fromkeys(k for k, _, _ in candidate)
        )
        if aot.wide_matrix_aot_functions(device, kinds) is not None:
            return candidate
    return baseline


@lru_cache(maxsize=32)
def _suffix_choices(
    steps: tuple[_Step, ...], n: int, device: torch.device
) -> tuple[tuple[_Pass, ...] | None, tuple[tuple[_Pass, ...], ...]]:
    """Reuse the calibrated factor planner for the full-state dependency cone."""
    costs = cuda_wide_matrix_costs(device, n) or cuda_ampere_factor_costs(device, n)
    if costs is None:
        return None, ()

    def schedule(order: tuple[_Step, ...]) -> tuple[float, tuple[_Pass, ...]]:
        masks = [
            (1 << step.bits[0]) | (1 << step.bits[1]) if len(step.bits) == 2 else 0
            for step in order
        ]
        counts = costs.factor_counts(masks, True)
        plan = []
        price = 0.0
        i = 0
        while i < len(order):
            cost, item = _priced_pass(order[i : i + counts[i]], costs)
            price += cost
            plan.append(item)
            i += counts[i]
        return price, tuple(plan)

    price, plan = schedule(steps)
    if len(steps) > 24:
        window = _window_order(steps)
        if window != steps:
            estimate, alternate = schedule(window)
            if estimate < price:
                plan, price = alternate, estimate
    if not costs.factor_bridge or len(steps) <= 24:
        return plan, ()

    policies: tuple[str, ...] = ("greedy", "reserve")
    if costs.factor_chain:
        policies += ("chain",)
        if costs.factor_star and costs.factor_mixed and costs.factor_ring:
            policies += ("extended",)
    plans = _fusion_plans(steps, costs, policies, 0.95 * price)
    choices: list[tuple[_Pass, ...]] = []
    for policy in policies:
        if policy != "extended" and choices:
            continue
        estimate, candidate = plans[policy]
        if estimate < 0.95 * price and any(
            k in _REQUIRED[policy] for k, _, _ in candidate
        ):
            choices.insert(0, candidate)
            price = estimate
    return plan, tuple(choices)


def _evolve_factors(
    n: int,
    split: int,
    prefix: tuple[_Step, ...],
    matrices: tuple[torch.Tensor, ...],
    functions: dict[WideArtifactKind, c_void_p],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    from ...kernels.triton.statevector.aot import launch as cuda_launch

    states = [
        torch.zeros((1, 1 << w), device=device, dtype=torch.complex64)
        for w in (split, n - split)
    ]
    for state in states:
        state[0, :1].fill_(1)
    for side, bits, i, branch in prefix:
        kind: WideArtifactKind = "matrix1" if len(bits) == 1 else "matrix2"
        state = states[side]
        first = cuda_launch.launch_wide_matrix_aot(
            functions[kind], kind, state, (matrices[i],), bits
        )
        if branch:
            second = cuda_launch.launch_wide_matrix_aot(
                functions[kind], kind, state, (matrices[i + 1],), bits
            )
            first = torch.cat((first, second))
        states[side] = first
    return states[0], states[1]


@lru_cache(maxsize=2)
def _compact_states(
    n: int, word: tuple[_GateKey, ...], partition: _Partition, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Cache only the immutable factors, never the returned full state."""
    from ...kernels.triton.statevector import runtime_tile_aot as aot

    steps, matrices, _ = _prepare(n, word, partition, device)
    prefix = tuple(step for step in steps if step.side != _FULL)
    functions = aot.wide_matrix_aot_functions(device, ("matrix1", "matrix2"))
    if functions is None:
        return None
    with torch.inference_mode(False), torch.no_grad():
        return _evolve_factors(n, partition.split, prefix, matrices, functions, device)


def try_cut(
    instructions: tuple[Instruction, ...], n: int, device: torch.device
) -> torch.Tensor | None:
    partition = _choose_split(instructions, n)
    if partition is None or torch.get_float32_matmul_precision() != "highest":
        return None
    # Reserve two full buffers for a possible suffix, compact factors,
    # transient branch buffers and GEMM workspace.
    if available_state_bytes(device) < (16 << n) + (1 << 30):
        return None
    from ...kernels.triton.statevector import runtime_tile_aot as aot
    from ...kernels.triton.statevector.aot import launch as cuda_launch

    split = partition.split
    expansion = None
    if partition.positions:
        expansion = aot.product_expansion_aot_function(device)
        if expansion is None:
            return None
    word = tuple(
        (i.name, i.wires, tuple(sorted(i.params.items()))) for i in instructions
    )
    steps, matrices, permutation = _prepare(n, word, partition, device)
    start = next((i for i, step in enumerate(steps) if step.side == _FULL), len(steps))
    if not partition.temporal and len(steps) - start > 24:
        return None
    suffix = _suffix(steps[start:], n, device) if start < len(steps) else ()
    if suffix is None:
        return None
    kinds: tuple[WideArtifactKind, ...] = tuple(
        dict.fromkeys(("matrix1", "matrix2", *(k for k, _, _ in suffix)))
    )
    functions = aot.wide_matrix_aot_functions(device, kinds)
    if functions is None:
        return None
    # Bound each cache entry to 64 MiB of complex64 amplitudes.
    elements = (1 << partition.limit) * ((1 << split) + (1 << (n - split)))
    if n <= 27 and elements <= 8 << 20:
        states = _compact_states(n, word, partition, device)
        if states is None:
            return None
    else:
        states = _evolve_factors(n, split, steps[:start], matrices, functions, device)
    # Sum outer products without complex conjugation, then finish in packed order.
    result = (states[0].T @ states[1]).reshape(1, -1)
    for kernel, offsets, bits in suffix:
        result = cuda_launch.launch_wide_matrix_aot(
            functions[kernel], kernel, result, tuple(matrices[i] for i in offsets), bits
        )
    if expansion is not None and permutation is not None:
        return cuda_launch.launch_product_expansion_aot(
            expansion, result, permutation, n
        )
    return result


_FACTOR_WINDOW = 1200


def try_full_factors(
    instructions: tuple[Instruction, ...], n: int, device: torch.device
) -> torch.Tensor | None:
    """Use the same precomposed factors when an initial graph cut is unavailable."""
    if (
        not 22 <= n <= 27
        or len(instructions) < 32
        or not all(_can_precompose(i) for i in instructions)
    ):
        return None
    if sum(len(i.wires) == 2 for i in instructions) < 8:
        return None
    from ...kernels.triton.statevector import runtime_tile_aot as aot
    from ...kernels.triton.statevector.aot import launch as cuda_launch

    if available_state_bytes(device) < (16 << n):
        return None
    # Each window starts with the previous output in logical qubit order.
    # A missing kernel discards the private state and retries the whole circuit.
    state = None
    for start in range(0, len(instructions), _FACTOR_WINDOW):
        word = tuple(
            (i.name, i.wires, tuple(sorted(i.params.items())))
            for i in instructions[start : start + _FACTOR_WINDOW]
        )
        steps, matrices, _ = _prepare(n, word, _Partition(0), device)
        schedule = _suffix(steps, n, device)
        if not schedule:
            return None
        functions = aot.wide_matrix_aot_functions(
            device, tuple(dict.fromkeys(k for k, _, _ in schedule))
        )
        if functions is None:
            return None
        if state is None:
            state = torch.zeros((1, 1 << n), device=device, dtype=torch.complex64)
            state[0, :1].fill_(1)
        for kind, offsets, bits in schedule:
            state = cuda_launch.launch_wide_matrix_aot(
                functions[kind], kind, state, tuple(matrices[i] for i in offsets), bits
            )
    return state
