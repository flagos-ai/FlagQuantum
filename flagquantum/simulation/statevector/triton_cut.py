"""Exact controlled-gate cuts for wide scalar statevector circuits."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch

from flagquantum.core.ir.circuit import Instruction

from .triton_cost import CudaLaunchCosts, cuda_wide_matrix_costs
from .triton_dense import _can_precompose, _GateKey
from .triton_layers import _operators, _parity_groups, _permutation_map

_MAX_CROSSINGS = 8
_FULL = 2


class _Step(NamedTuple):
    side: int
    bits: tuple[int, ...]
    offset: int
    branch: bool


class _Partition(NamedTuple):
    split: int
    # Logical wire -> axis in the packed left/right state. Empty for identity.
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
    """Yield the crossing count and left-wire mask of each promising cut."""
    widths = range(max(10, n - 16), min(n - 10, 16) + 1)
    # Repeated gates count separately because each crossing doubles the terms.
    adjacency = np.zeros((n, n), dtype=np.int32)
    for a, b in edges:
        adjacency[a, b] += 1
        adjacency[b, a] += 1
    degree = adjacency.sum(axis=1)
    # Keep the original order as a candidate. The Fiedler vector places
    # strongly coupled vertices close together even under arbitrary labeling.
    _, vectors = np.linalg.eigh(np.diag(degree) - adjacency)
    natural = tuple(range(n))
    orders = [natural, tuple(map(int, np.argsort(vectors[:, 1])))]
    # Grow one cluster per seed by minimizing the increase in cut weight.
    # Grow all seeds together to avoid a Python loop per seed and wire.
    seeds = np.arange(n)
    clusters = np.empty((n, 16), dtype=np.intp)
    clusters[:, 0] = seeds
    delta = np.broadcast_to(degree, (n, n)).copy()
    for col in range(1, 16):
        last = clusters[:, col - 1]
        delta -= 2 * adjacency[last]
        delta[seeds, last] = 4 * len(edges)
        clusters[:, col] = delta.argmin(axis=1)
    orders.extend(map(tuple, clusters.tolist()))

    for order in orders:
        left: set[int] = set()
        weight = 0
        for k, w in enumerate(order[:16], 1):
            weight += int(degree[w]) - 2 * sum(int(adjacency[w, v]) for v in left)
            left.add(w)
            if k not in widths or weight > 11:
                continue
            # Keep the low address bits in the right factor when possible.
            first = set(natural) - left if n - 1 in left else left
            yield weight, sum(1 << v for v in first)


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
    masks = tuple((1 << a) | (1 << b) for a, b in edges)
    all_wires = (1 << n) - 1

    def score(left: int, limit: int) -> float:
        blocked = branches = compact = 0
        for mask in masks:
            if not blocked & mask:
                if (left & mask) in (0, mask):
                    compact += 1
                    continue
                if branches < limit:
                    branches += 1
                    compact += 1
                    continue
            blocked |= mask
            if blocked == all_wires:
                break
        # Express savings in two-wire gates. Allow one four-gate pass
        # for permutation and one per 64 terms for the final contraction.
        permutation = left != (1 << left.bit_count()) - 1
        return compact - 4 * permutation - (1 << branches) / 16

    best = None
    maximum = float(minimum)
    candidates = set()
    for end in windows:
        # At each window boundary, consider all balanced spectral and
        # region-growing candidates before selecting by temporal savings.
        for _, left in _balanced_masks(n, edges[:end]):
            if left in candidates:
                continue
            candidates.add(left)
            for limit in range(4, _MAX_CROSSINGS + 1):
                saved = score(left, limit)
                if saved > maximum:
                    maximum = saved
                    best = (left, limit)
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
    wires: tuple[tuple[int, ...], ...],
    groups: tuple[tuple[bool, tuple[int, ...]], ...],
) -> tuple[_Partition, int, tuple[int, ...]] | None:
    """Choose complete phase and mixer levels for compact evolution."""
    edges = tuple(w for w in wires if len(w) == 2)
    partition = _graph_partition(n, edges)
    if partition is None:
        # A deep circuit can exceed the whole-program crossing budget
        # even when its first phase has a narrow cut.
        first = next(indices for phase, indices in groups if phase)
        partition = _graph_partition(n, tuple(wires[i] for i in first))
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
                a, b = wires[index]
                crossings += (positions[a] < split) != (positions[b] < split)
            if crossings > partition.limit:
                break
            passes += 1
        else:
            passes += (len({wires[i][0] for i in indices}) + 7) // 8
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
    if not 25 <= n <= 30 or not minimum <= len(instructions) <= 1200:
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

    def emit(wires: tuple[int, ...], branch: bool = False) -> int:
        nonlocal size
        level = max(levels[w] for w in wires)
        side = _FULL if not split or level > limit else int(wires[0] >= split)
        bits = tuple((n if side else split) - 1 - w for w in wires)
        for w in wires:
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
) -> tuple[tuple[_Step, ...], np.ndarray]:
    """Bind fresh matrices to the cached schedule, including the no-cut case."""
    plan = _layout(n, tuple((g[0], g[1]) for g in word), split, limit)
    ops = _operators(word)
    identity = np.eye(2, dtype=np.complex128)
    ops.append(identity)
    for i, prev in plan.unary:
        ops[i] = ops[i] @ ops[prev]
    packed = np.zeros((plan.size, 16), dtype=np.complex128)
    matrices = packed.reshape(-1, 4, 4)
    if plan.pairs:
        gates, left, right, dest = zip(*plan.pairs, strict=True)
        a = np.asarray([ops[i] for i in left], dtype=np.complex128)
        b = np.asarray([ops[i] for i in right], dtype=np.complex128)
        # Batched Kronecker products preserve the original operand order.
        local = a[:, :, None, :, None] * b[:, None, :, None, :]
        matrices[list(dest)] = np.asarray([ops[i] for i in gates]) @ local.reshape(
            -1, 4, 4
        )
    small = packed[:, :4].reshape(-1, 2, 2)
    for i, left, right, dest in plan.branches:
        op = ops[i]
        if word[i][0] == "rxx":
            small[dest] = ops[left]
            small[dest + 1] = ops[left][::-1]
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
            update = np.kron(small[index], identity)
        if reverse:
            update = update.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
        matrices[dest] = update @ matrices[dest]
    return plan.steps, packed.astype(np.complex64)


@lru_cache(maxsize=16)
def _permutation(positions: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.from_numpy(_permutation_map(positions)).to(device)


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
        return steps, torch.from_numpy(packed).to(device).unbind(), permutation


def _window_order(steps: tuple[_Step, ...]) -> tuple[_Step, ...]:
    """Build disjoint four-gate tiles from a rolling dependency frontier."""
    pending = list(steps)
    result = []
    while pending:
        # Only the first pending operation on each wire can enter this tile.
        # Reserve at most one low address bit to keep quad loads coalesced.
        busy = set()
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


_Pass = tuple[str, tuple[int, ...], tuple[int, ...]]


class _Frontier(NamedTuple):
    parents: list[set[int]]
    successors: list[list[int]]
    height: list[int]
    low: list[int]


def _frontier(steps: tuple[_Step, ...]) -> _Frontier:
    """Share wire dependencies and critical paths across scheduling policies."""
    # Reverse critical path priority
    parents = []
    last = {}
    successors = [[] for s in steps]
    for i, s in enumerate(steps):
        pred = {last[b] for b in s.bits if b in last}
        parents.append(pred)
        for b in s.bits:
            last[b] = i
        for p in pred:
            successors[p].append(i)
    height = [0] * len(steps)
    for i in reversed(range(len(steps))):
        height[i] = 1 + max((height[j] for j in successors[i]), default=0)
    low = [sum(b < 3 for b in s.bits) for s in steps]
    return _Frontier(parents, successors, height, low)


def _chain_pair(
    steps: tuple[_Step, ...],
    pairs: list[int],
    successors: list[list[int]],
    remaining: list[int],
) -> list[int]:
    """Find two independent ordered paths AB -> BC -> CD."""
    paths: list[tuple[int, int, int, set[int]]] = []
    for i in pairs:
        for j in successors[i]:
            if remaining[j] != 1 or len(steps[j].bits) != 2:
                continue
            for k in successors[j]:
                if remaining[k] != 1 or len(steps[k].bits) != 2:
                    continue
                # The ends must be disjoint. This excludes a star or
                # triangle, including a third gate waiting on both i and j.
                wires = set(steps[i].bits + steps[k].bits)
                if len(wires) != 4:
                    continue
                for a, b, c, previous in paths:
                    if (
                        previous.isdisjoint(wires)
                        and sum(bit < 3 for bit in previous | wires) <= 2
                    ):
                        return [a, b, c, i, j, k]
                paths.append((i, j, k, wires))
    return []


def _bridge_order(
    steps: tuple[_Step, ...],
    frontier: _Frontier,
    *,
    reserve: bool = False,
    chains: bool = False,
) -> Iterator[tuple[_Step, ...]]:
    """Pack disjoint bridges or ordered chains from the dependency frontier."""
    parents, successors, height, low = frontier
    ready = {i for i, p in enumerate(parents) if not p}
    remaining = list(map(len, parents))

    while ready:
        pairs = sorted(
            (i for i in ready if len(steps[i].bits) == 2), key=lambda i: (-height[i], i)
        )
        selected = (
            _chain_pair(steps, pairs, successors, remaining)
            if chains and len(pairs) >= 2
            else []
        )
        bridges = []
        if not selected and len(pairs) >= 4:
            # Each connector must be the immediate successor on both
            # wires. Order its two predecessors by the connector operands.
            for i in pairs:
                for j in successors[i]:
                    if (
                        len(parents[j]) == 2
                        and i == min(parents[j])
                        and parents[j] <= ready
                    ):
                        x, y = sorted(parents[j])
                        if len(steps[y].bits) != 2:
                            continue
                        if steps[j].bits[0] not in steps[x].bits:
                            x, y = y, x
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
        if not selected:
            if reserve and pairs:
                # A lone path can pair with another path in a later layer.
                # Prefer advancing other critical wires. Break ties by
                # consuming low bits here, where they cost less than in bridges.
                keep = bridges[0][:2] if bridges else ()
                pairs.sort(key=lambda i: (i in keep, -height[i], -low[i]))
            nlow = 0
            for i in pairs:
                if low[i] + nlow <= 1:
                    selected.append(i)
                    nlow += low[i]
                    if len(selected) == 4:
                        break
            if len(selected) < 4:
                selected = pairs[:3] or [min(ready)]
        yield tuple(steps[i] for i in selected)
        for i in selected:
            ready.remove(i)
            for j in successors[i]:
                remaining[j] -= 1
                if not remaining[j]:
                    ready.add(j)


def _bridge_plan(
    steps: tuple[_Step, ...],
    costs: CudaLaunchCosts,
    frontier: _Frontier,
    *,
    reserve: bool,
    chains: bool = False,
) -> tuple[float, tuple[_Pass, ...]]:
    plan = []
    price = 0.0
    for group in _bridge_order(steps, frontier, reserve=reserve, chains=chains):
        bits = tuple(b for step in group for b in step.bits)
        size = len(group)
        low = sum(b < 3 for b in bits[:8])
        if size == 6 and len(set(bits[:8])) < 8:
            kind = "factor-chain"
            price += costs.factor_chain[sum(b < 3 for b in set(bits))]
        elif size == 6:
            kind = "factor-bridge"
            price += costs.factor_bridge[low]
        elif size == 4:
            kind = "factor-quad"
            price += costs.factor_quad[low]
        elif size in (2, 3):
            kind = "factor-pair" if size == 2 else "factor-triple"
            consecutive = 0
            while consecutive in bits:
                consecutive += 1
            timings = costs.factor_pair if size == 2 else costs.factor_triple
            if consecutive >= len(timings):
                return float("inf"), ()
            price += timings[consecutive]
        elif len(bits) == 2:
            kind = "matrix2" if low else "grouped-matrix"
            price += costs.matrix_2q[low]
        else:
            kind = "matrix1"
            price += costs.matrix_1q[low]
        plan.append((kind, tuple(s.offset for s in group), bits))
    return price, tuple(plan)


def _suffix(
    steps: tuple[_Step, ...], n: int, device: torch.device
) -> tuple[_Pass, ...] | None:
    from ..kernels.triton.statevector import runtime_tile_aot as aot

    baseline, alternate = _suffix_choices(steps, n, device)
    if (
        alternate
        and aot.wide_matrix_aot_functions(
            device, tuple(dict.fromkeys(k for k, _, _ in alternate))
        )
        is not None
    ):
        return alternate
    return baseline


@lru_cache(maxsize=32)
def _suffix_choices(
    steps: tuple[_Step, ...], n: int, device: torch.device
) -> tuple[tuple[_Pass, ...] | None, tuple[_Pass, ...]]:
    """Reuse the calibrated factor planner for the full-state dependency cone."""
    from .triton_program import _calibrated_schedule_us, _factor_steps, _MatrixSchedule

    costs = cuda_wide_matrix_costs(device, n)
    if costs is None:
        return None, ()

    def schedule(order):
        wires = tuple(tuple(n - 1 - b for b in step.bits) for step in order)
        sequence = (
            ("dense_region" if len(q) == 2 else "single_qubit_region", i, i + 1)
            for i, q in enumerate(wires)
        )
        packed = tuple(_factor_steps(sequence, wires, n, costs, factor_quads=True))
        price = _calibrated_schedule_us(_MatrixSchedule((), wires, packed, 0), n, costs)
        return price, packed

    original = steps
    price, packed = schedule(steps)
    if len(steps) > 24:
        candidate = _window_order(steps)
        if candidate != steps:
            estimate, alternate = schedule(candidate)
            if estimate < price:
                steps, packed, price = candidate, alternate, estimate
    plan = []
    for kind, start, stop in packed:
        group = steps[start:stop]
        bits = tuple(b for step in group for b in step.bits)
        if kind == "single_qubit_region":
            kernel = "matrix1"
        elif kind == "dense_region":
            kernel = "grouped-matrix" if min(bits) >= 3 else "matrix2"
        else:
            kernel = kind.replace("_", "-")
        plan.append((kernel, tuple(s.offset for s in group), bits))
    if costs.factor_bridge and len(original) > 24:
        frontier = _frontier(original)
        # Retry only when greedy packing misses the savings threshold.
        limit = 0.95 * price
        for reserve in (False, True):
            estimate, bridge = _bridge_plan(original, costs, frontier, reserve=reserve)
            if estimate < limit and any(k == "factor-bridge" for k, _, _ in bridge):
                return tuple(plan), bridge
        if costs.factor_chain:
            estimate, chain = _bridge_plan(
                original, costs, frontier, reserve=False, chains=True
            )
            if estimate < limit and any(k == "factor-chain" for k, _, _ in chain):
                return tuple(plan), chain
    return tuple(plan), ()


def _evolve_factors(
    n: int,
    split: int,
    prefix: tuple[_Step, ...],
    matrices: tuple[torch.Tensor, ...],
    functions,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    from ..kernels.triton.statevector import runtime_tile_aot as aot

    states = [
        torch.zeros((1, 1 << w), device=device, dtype=torch.complex64)
        for w in (split, n - split)
    ]
    for state in states:
        state[0, :1].fill_(1)
    for side, bits, i, branch in prefix:
        kind = "matrix1" if len(bits) == 1 else "matrix2"
        state = states[side]
        first = aot.launch_wide_matrix_aot(
            functions[kind], kind, state, (matrices[i],), bits
        )
        if branch:
            second = aot.launch_wide_matrix_aot(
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
    from ..kernels.triton.statevector import runtime_tile_aot as aot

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
    free, _ = torch.cuda.mem_get_info(device)
    reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if free + reusable < (16 << n) + (1 << 30):
        return None
    from ..kernels.triton.statevector import runtime_tile_aot as aot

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
    kinds = tuple(dict.fromkeys(("matrix1", "matrix2", *(k for k, _, _ in suffix))))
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
        result = aot.launch_wide_matrix_aot(
            functions[kernel], kernel, result, tuple(matrices[i] for i in offsets), bits
        )
    if expansion is not None and permutation is not None:
        return aot.launch_product_expansion_aot(expansion, result, permutation, n)
    return result


def try_full_factors(
    instructions: tuple[Instruction, ...], n: int, device: torch.device
) -> torch.Tensor | None:
    """Use the same precomposed factors when an initial graph cut is unavailable."""
    if (
        not 22 <= n <= 27
        or not 32 <= len(instructions) <= 1200
        or not all(_can_precompose(i) for i in instructions)
    ):
        return None
    if sum(len(i.wires) == 2 for i in instructions) < 8:
        return None
    from ..kernels.triton.statevector import runtime_tile_aot as aot

    free, _ = torch.cuda.mem_get_info(device)
    if free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(
        device
    ) < (16 << n):
        return None
    word = tuple(
        (i.name, i.wires, tuple(sorted(i.params.items()))) for i in instructions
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
    state = torch.zeros((1, 1 << n), device=device, dtype=torch.complex64)
    state[0, :1].fill_(1)
    for kind, offsets, bits in schedule:
        state = aot.launch_wide_matrix_aot(
            functions[kind], kind, state, tuple(matrices[i] for i in offsets), bits
        )
    return state
