"""Dependency partitions within fixed-layout, rank-local forward intervals."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from flagquantum.simulation.kernels.dispatch import _load_cataloged_tensor_kernel

from .environment import get_bool
from .shard_cost import ShardCost

if TYPE_CHECKING:
    from .forward_sweep import _ShardedForwardSweep


@dataclass(frozen=True)
class Tile:
    bits: tuple[int, ...]
    matrices: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class Partition:
    stop: int
    tiles: tuple[Tile, ...]


def partition_width(sweep: _ShardedForwardSweep) -> int:
    if (
        not all(sweep.layer_options)
        or torch.is_grad_enabled()
        or not get_bool("FQ_STATEVECTOR_SHARD_PARTITION", True)
    ):
        return 0
    return 8 if get_bool("FQ_STATEVECTOR_SHARD_TILES", True) else 4


def schedule(
    bits: tuple[tuple[int, ...], ...], width: int, *, bridges: bool = False
) -> tuple[tuple[int, ...], ...]:
    """Group ready factors and optionally include their immediate connectors."""
    from flagquantum.simulation.statevector.triton_cut import (
        _bridge_candidates,
        _frontier,
        _Step,
    )

    graph = _frontier(tuple(_Step(2, b, i, False) for i, b in enumerate(bits)))
    degree = graph.indegree.copy()
    ready = {i for i, d in enumerate(degree) if d == 0}
    passes = []
    while ready:
        pairs = sorted(
            (i for i in ready if len(bits[i]) == 2), key=lambda i: (-graph.height[i], i)
        )
        singles = sorted(i for i in ready if len(bits[i]) == 1)
        group = []
        if bridges and width == 8:
            group, _ = _bridge_candidates(graph, ready, pairs)
        if not group:
            group = pairs[: width // 2]
        if len(group) * 2 < width and singles:
            group.append(singles[0])
        passes.append(tuple(group))
        for i in group:
            ready.remove(i)
            for j in graph.successors[i]:
                degree[j] -= 1
                if not degree[j]:
                    ready.add(j)
    return tuple(passes)


def _factors(
    word: tuple[tuple[int, ...], ...],
) -> tuple[list[tuple[int, ...]], list[list[int]]]:
    """Each unary gate joins its previous pair or waits for its first pair."""
    bits = []
    groups: list[list[int]] = []
    pending: dict[int, list[int]] = {}
    last: dict[int, int] = {}
    for index, wires in enumerate(word):
        if len(wires) == 1:
            bit = wires[0]
            if bit in last:
                groups[last[bit]].append(index)
            else:
                pending.setdefault(bit, []).append(index)
        else:
            a, b = wires
            if a in last and last[a] == last.get(b) and bits[last[a]] == wires:
                groups[last[a]].append(index)
                continue
            last[a] = last[b] = len(groups)
            bits.append(wires)
            groups.append([*pending.pop(a, []), *pending.pop(b, []), index])
    rest = list(pending)
    for i in range(0, len(rest), 2):
        pair = tuple(rest[i : i + 2])
        bits.append(pair)
        groups.append([j for wire in pair for j in pending[wire]])
    return bits, groups


def _compose(
    bits: tuple[int, ...],
    indices: list[int],
    word: tuple[tuple[int, ...], ...],
    matrices: tuple[torch.Tensor, ...],
    identity: torch.Tensor,
) -> torch.Tensor:
    value = None
    for i in indices:
        m = matrices[i]
        if len(bits) == 2 and len(word[i]) == 1:
            m = (
                torch.kron(m, identity)
                if word[i][0] == bits[0]
                else torch.kron(identity, m)
            )
        value = m if value is None else m @ value
    assert value is not None
    return value.contiguous()


def _tile(
    group: tuple[int, ...], bits: list[tuple[int, ...]], factors: list[torch.Tensor]
) -> Tile:
    if len(group) != 6:
        return Tile(
            tuple(b for i in group for b in bits[i]), tuple(factors[i] for i in group)
        )
    # Two AB,CD -> BC paths. Reorient the parents to leave the connector
    # untouched, including its control/target order.
    wires = []
    matrices = []
    for k, i in enumerate(group[:4]):
        connector = bits[group[4 + k // 2]][k % 2]
        if bits[i][1 - k % 2] == connector:
            wires.extend(bits[i])
            matrices.append(factors[i])
        else:
            wires.extend(reversed(bits[i]))
            matrices.append(
                factors[i]
                .view(2, 2, 2, 2)
                .permute(1, 0, 3, 2)
                .reshape(4, 4)
                .contiguous()
            )
    return Tile(tuple(wires), (*matrices, factors[group[4]], factors[group[5]]))


def _compile(sweep: _ShardedForwardSweep, index: int) -> Partition:
    instructions = sweep.ir.instructions
    local = sweep.ir.n_wires - len(sweep.plan.sharded_qubits)
    operands = []
    for j in range(index, min(index + 512, len(instructions))):
        gate = instructions[j]
        if (
            (j != index and j in sweep.swaps_before)
            or gate.metadata
            or gate.matrix is not None
            or gate.name not in {"rx", "ry", "rz", "h", "x", "y", "z", "cx"}
        ):
            break
        bits = tuple(local - 1 - sweep.persistent_mapping[w] for w in gate.wires)
        if min(bits) < 0 or len(bits) != (2 if gate.name == "cx" else 1):
            break
        operands.append(bits)
    stop = index + len(operands)
    skip = Partition(max(index + 1, stop), ())
    word = tuple(operands)
    if (
        len(word) < 9
        or len({b for g in word for b in g}) < 6
        or sum(len(g) == 2 for g in word) < 3
    ):
        return skip
    bits, groups = _factors(word)
    order = schedule(tuple(bits), sweep.partition_width)
    # A long linear CX network already has a one-pass permutation.
    # Require enough rotations to amortize building the dense factors.
    if (
        len(order) * 3 > len(word)
        or max(len(g) for g in order) < 2
        or sum(len(g) == 1 for g in word) < 2 * len(order)
    ):
        return skip
    if sweep.partition_width == 8 and len(order) >= 2:
        alternate = schedule(tuple(bits), 8, bridges=True)
        if get_bool("FQ_STATEVECTOR_SHARD_COST", True):
            from flagquantum.simulation.kernels.triton.statevector.shard_aot import (
                missing_variants,
            )

            model = ShardCost(local)
            candidates = [
                order,
                alternate,
                schedule(tuple(bits), 6),
                schedule(tuple(bits), 4),
            ]
            missing = missing_variants(sweep.matrices[index].device)
            order = min(
                candidates,
                key=lambda groups: model.schedule(groups, tuple(bits), missing),
            )
            if sweep.auto_layout and get_bool("FQ_STATEVECTOR_PLAN_FUSION", True):
                from .shard_schedule import fused_schedule

                order = fused_schedule(tuple(bits), order, model, missing)
        elif len(alternate) < len(order):
            order = alternate
    matrices = sweep.matrices[index:stop]
    if any(
        m.shape != (1 << len(w),) * 2 or not m.is_contiguous()
        for w, m in zip(word, matrices, strict=True)
    ):
        return skip
    identity = torch.eye(2, device=matrices[0].device, dtype=matrices[0].dtype)
    factors = [
        _compose(b, g, word, matrices, identity)
        for b, g in zip(bits, groups, strict=True)
    ]
    return Partition(stop, tuple(_tile(g, bits, factors) for g in order))


def try_partition(sweep: _ShardedForwardSweep, index: int) -> int | None:
    key = (index, sweep.partition_width)
    cache = sweep.layers.partitions
    if key not in cache:
        cache[key] = _compile(sweep, index)
    plan = cache[key]
    sweep.partition_end = plan.stop
    if not plan.tiles:
        return None
    state = sweep.shard_state.amplitudes
    decision = sweep._local_1q
    apply = _load_cataloged_tensor_kernel(decision.require_implementation())
    for tile in plan.tiles:
        if len(tile.bits) == 1:
            apply(state, tile.matrices[0], bit_position=tile.bits[0], output=state)
        else:
            apply(
                state,
                tile.matrices[0],
                bit_position=tile.bits[0],
                tile_bits=tile.bits,
                shard_functions=sweep.shard_functions,
                tile_tail=tile.matrices[1:],
                output=state,
            )
        feature = (
            "local_factor_bridge"
            if len(tile.matrices) == 6
            else f"local_factor_tile_{len(tile.bits)}"
        )
        sweep.kernel_dispatch_evidence.record(replace(decision, feature=feature))
    sweep.local_count += plan.stop - index
    sweep.peak_scratch = max(sweep.peak_scratch, state.numel() * state.element_size())
    return plan.stop
