"""Exact controlled-gate cuts for wide scalar statevector circuits."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch

from flagquantum.core.ir.circuit import Instruction

from ..matrices import u3_mat
from .triton_cost import cuda_wide_matrix_costs
from .triton_dense import _can_precompose, _GateKey
from .triton_layers import _matrix, _permutation_map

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
    for seed in natural:
        order = [seed]
        delta = degree.copy()
        while len(order) < 16:
            delta -= 2 * adjacency[order[-1]]
            delta[order[-1]] = 4 * len(edges)
            order.append(int(delta.argmin()))
        orders.append(tuple(order))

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
                return None
            ends.append(i)
            if len(ends) == 5:
                break
            seen = 0
        seen |= mask
    if len(ends) < 3:
        return None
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
    maximum = n
    candidates = set()
    for end in ends[1:]:
        # At each matching boundary, consider all balanced spectral and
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


def _choose_split(instructions: tuple[Instruction, ...], n: int) -> _Partition | None:
    """Bound the number of product terms and the size of both local states."""
    if not 25 <= n <= 30 or not 128 <= len(instructions) <= 1200:
        return None
    edges = []
    for item in instructions:
        if len(item.wires) == 2:
            if item.name not in ("cx", "cz", "rxx"):
                return None
            a, b = item.wires
            edges.append((a, b))
    if len(edges) < 2 * n or not all(_can_precompose(i) for i in instructions):
        return None
    pairs = tuple(edges)
    if len(edges) >= 3 * n:
        static = _graph_partition(n, pairs)
        if static is not None:
            return static
    return _temporal_partition(n, pairs)


def _operators(word: tuple[_GateKey, ...]) -> list[np.ndarray]:
    # Compiled single-qubit rotations dominate cold preparation. Evaluate the
    # same U3 implementation as gate_matrix in a single CPU batch.
    rows = []
    for name, _, params in word:
        if name == "u3":
            values = dict(params)
            rows.append((values["theta"], values["phi"], values["lbd"]))
    rotations = (
        iter(u3_mat(torch.tensor(rows, device="cpu", dtype=torch.float32)).numpy())
        if rows
        else iter(())
    )
    return [next(rotations) if gate[0] == "u3" else _matrix(gate) for gate in word]


def _lower(
    n: int, word: tuple[_GateKey, ...], split: int, limit: int = _MAX_CROSSINGS
) -> tuple[tuple[_Step, ...], np.ndarray]:
    """Delay rank doubling until independent local work is done.

    With split zero all operations use the full-state schedule directly.
    """
    levels = [0] * n
    buckets: list[list[_Step]] = [[]]
    matrices: list[np.ndarray] = []
    identity = np.eye(2, dtype=np.complex128)
    pending = [identity] * n
    last_full: dict[int, _Step] = {}

    def emit(wires: tuple[int, ...], *blocks: np.ndarray) -> None:
        level = max(levels[w] for w in wires)
        side = _FULL if not split or level > limit else int(wires[0] >= split)
        bits = tuple((n if side else split) - 1 - w for w in wires)
        for w in wires:
            levels[w] = level
            pending[w] = identity

        step = _Step(side, bits, len(matrices), len(blocks) == 2)
        if side == _FULL:
            # Two updates can be multiplied when the previous pair is still
            # the last operation on every affected wire. A trailing unary
            # update only needs its own wire to be free.
            prior = last_full.get(bits[0])
            if prior is not None and all(last_full.get(bit) is prior for bit in bits):
                update = blocks[0]
                if len(bits) == 1:
                    update = (
                        np.kron(update, identity)
                        if bits[0] == prior.bits[0]
                        else np.kron(identity, update)
                    )
                elif bits != prior.bits:
                    update = (
                        update.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
                    )
                matrices[prior.offset] = update @ matrices[prior.offset]
                return
            if len(bits) == 2:
                for bit in bits:
                    last_full[bit] = step
        buckets[level].append(step)
        matrices.extend(blocks)

    for (name, wires, _), op in zip(word, _operators(word), strict=True):
        if len(wires) == 1:
            wire = wires[0]
            pending[wire] = op @ pending[wire]
            continue
        a, b = wires
        crossing = (a < split) != (b < split)
        # Once the term budget is spent, only the forward dependency cone
        # of later crossings needs to run on the materialized state.
        if crossing and len(buckets) > limit:
            if len(buckets) == limit + 1:
                buckets.append([])
            levels[a] = levels[b] = limit + 1
            crossing = False
        if not crossing:
            emit(wires, op @ np.kron(pending[a], pending[b]))
            continue
        # CX and CZ have the exact decomposition P0 x I + P1 x U.
        # Stack both sides in the same branch order, even for reversed controls.
        levels[a] = levels[b] = len(buckets)
        buckets.append([])
        if name == "rxx":
            # RXX = I x (cos(theta/2) I) + X x (-i sin(theta/2) X).
            emit((a,), pending[a], pending[a][::-1])
            emit((b,), op[:2, :2] @ pending[b], op[:2, 2:] @ pending[b])
            continue
        emit((a,), np.diag([1, 0]) @ pending[a], np.diag([0, 1]) @ pending[a])
        emit((b,), op[:2, :2] @ pending[b], op[2:, 2:] @ pending[b])
    for w, matrix in enumerate(pending):
        if matrix is not identity:
            emit((w,), matrix)
    packed = np.zeros((len(matrices), 16), dtype=np.complex64)
    for row, matrix in zip(packed, matrices, strict=True):
        row[: matrix.size] = matrix.reshape(-1)
    return tuple(step for bucket in buckets for step in bucket), packed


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
            permutation = torch.from_numpy(_permutation_map(positions)).to(device)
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


@lru_cache(maxsize=32)
def _suffix(
    steps: tuple[_Step, ...], n: int, device: torch.device
) -> tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...] | None:
    """Reuse the calibrated factor planner for the full-state dependency cone."""
    from .triton_program import _calibrated_schedule_us, _factor_steps, _MatrixSchedule

    costs = cuda_wide_matrix_costs(device, n)
    if costs is None:
        return None

    def schedule(order):
        wires = tuple(tuple(n - 1 - b for b in step.bits) for step in order)
        sequence = (
            ("dense_region" if len(q) == 2 else "single_qubit_region", i, i + 1)
            for i, q in enumerate(wires)
        )
        packed = tuple(_factor_steps(sequence, wires, n, costs, factor_quads=True))
        price = _calibrated_schedule_us(_MatrixSchedule((), wires, packed, 0), n, costs)
        return price, packed

    price, packed = schedule(steps)
    if len(steps) > 24:
        candidate = _window_order(steps)
        if candidate != steps:
            estimate, alternate = schedule(candidate)
            if estimate < price:
                steps, packed = candidate, alternate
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
    return tuple(plan)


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
    states = [
        torch.zeros((1, 1 << w), device=device, dtype=torch.complex64)
        for w in (split, n - split)
    ]
    for state in states:
        state[0, :1].fill_(1)
    for side, bits, i, branch in steps[:start]:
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
