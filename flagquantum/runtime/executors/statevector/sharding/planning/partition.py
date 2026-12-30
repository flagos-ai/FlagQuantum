"""Dependency partitions within fixed-layout, rank-local forward intervals."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from flagquantum.simulation.kernels.dispatch import _load_cataloged_tensor_kernel
from flagquantum.simulation.statevector.adjoint import _is_diagonal_instruction

from ...environment import get_bool
from .cost import ShardCost
from .policy import is_controlled_pair, is_matrix_gate

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import Instruction

    from ...forward_sweep import _ShardedForwardSweep
    from .schedule import Groups


@dataclass(frozen=True)
class Tile:
    bits: tuple[int, ...]
    matrices: tuple[torch.Tensor, ...]
    omitted: int = 0
    controlled: bool = False
    parent_mask: int | None = None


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


def local_gate_axes(
    instruction: Instruction, mapping: tuple[int, ...], local_bits: int
) -> tuple[int, ...] | None:
    """Return rank-local axes, or None for a communication-free rank gate."""
    axes = tuple(local_bits - 1 - mapping[int(w)] for w in instruction.wires)
    if all(axis >= 0 for axis in axes):
        return axes
    if _is_diagonal_instruction(instruction):
        return None
    if is_controlled_pair(instruction) and axes[0] < 0 and axes[1] >= 0:
        return None
    raise ValueError(
        f"nonlocal {instruction.name} in a fixed-layout segment: "
        f"mapping={mapping}, local_bits={local_bits}"
    )


def free_gate_cost(
    model: ShardCost, instruction: Instruction, mapping: tuple[int, ...]
) -> float:
    """Price a rank-spanning diagonal or rank-controlled target memory pass."""
    axes = tuple(model.local_bits - 1 - mapping[int(w)] for w in instruction.wires)
    if _is_diagonal_instruction(instruction):
        local = tuple(axis for axis in axes if axis >= 0)
        tile = local if local else (0,)
    else:
        tile = (axes[-1],)
    return model.tile(tile)


def schedule(bits: Groups, width: int, *, bridges: bool = False) -> Groups:
    """Group ready factors and optionally include their immediate connectors."""
    from flagquantum.simulation.statevector.triton.cut import _bridge_candidates

    from .schedule import factor_frontier

    graph = factor_frontier(bits)
    degree = graph.indegree.copy()
    ready = {i for i, d in enumerate(degree) if d == 0}
    passes = []
    while ready:
        pairs = sorted(
            (i for i in ready if len(bits[i]) == 2), key=lambda i: (-graph.height[i], i)
        )
        singles = sorted(i for i in ready if len(bits[i]) == 1)
        group: list[int] = []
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
    word: Groups,
) -> tuple[list[tuple[int, ...]], list[list[int]]]:
    """Each unary gate joins its previous pair or waits for its first pair."""
    bits: list[tuple[int, ...]] = []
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
    word: Groups,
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
    wires: list[int] = []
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


def _admit(
    word: Groups, width: int, names: tuple[str, ...]
) -> tuple[list[tuple[int, ...]], list[list[int]], Groups] | None:
    """Share the exact tile eligibility rules with rank placement."""
    # Only CX pairs have a cheaper permutation path. Other pairs need
    # their actual 4x4 matrices even in short or serial intervals.
    cx_only = not names or all(
        len(bits) == 1 or name == "cx" for bits, name in zip(word, names, strict=True)
    )
    if cx_only and (
        len(word) < 9
        or len({b for g in word for b in g}) < 6
        or sum(len(g) == 2 for g in word) < 3
    ):
        return None
    bits, groups = _factors(word)
    order = schedule(tuple(bits), width)
    # A long linear CX network already has a one-pass permutation.
    # Require enough rotations to amortize building the dense factors.
    if cx_only and (
        len(order) * 3 > len(word)
        or max(len(g) for g in order) < 2
        or sum(len(g) == 1 for g in word) < 2 * len(order)
    ):
        return None
    return bits, groups, order


def _candidate_orders(axes: Groups, order: Groups) -> tuple[Groups, ...]:
    """Keep cost estimation and execution in the same tie-breaking order."""
    return order, schedule(axes, 8, bridges=True), schedule(axes, 6), schedule(axes, 4)


def interval_cost(model: ShardCost, word: Groups, names: tuple[str, ...] = ()) -> float:
    """Estimate local passes after a cut. Never inspect rank-local artifacts."""
    from ..execution.cx import inplace_length

    if len(word) > 512:
        return sum(
            interval_cost(model, word[i : i + 512], names[i : i + 512])
            for i in range(0, len(word), 512)
        )
    admitted = _admit(word, 8, names)
    if admitted is not None:
        bits, _, order = admitted
        axes = tuple(bits)
        return min(model.schedule(g, axes) for g in _candidate_orders(axes, order))
    # The fallback dispatcher binds independent 4/2/1 rotations and
    # exchanges involutions in one pass, regardless of scratch capacity.
    cost = 0.0
    i = 0
    while i < len(word):
        j = i
        if len(word[i]) == 1:
            used = set()
            while (
                j < min(i + 4, len(word))
                and len(word[j]) == 1
                and word[j][0] not in used
            ):
                used.add(word[j][0])
                j += 1
            width = 4 if j - i == 4 else 2 if j - i >= 2 else 1
            cost += model.tile(tuple(w[0] for w in word[i : i + width]))
            i += width
            continue
        while j < len(word) and len(word[j]) == 2:
            j += 1
        gather = model.shard_bytes <= 512 << 20
        length = inplace_length(word[i:j], gather=gather)
        if not length and gather and j - i >= 4:
            length = j - i
        if length:
            cost += model.launch + 2 * model.shard_bytes / model.memory
            i += length
        else:
            cost += model.tile(word[i])
            i += 1
    return cost


def _half_order(tiles: tuple[Tile, ...], high: int) -> tuple[Tile, ...]:
    """Move only tiles independent of all deferred operations to the front."""
    early = []
    late = []
    blocked = {high}
    for tile in tiles:
        if len(tile.bits) > 1 and blocked.isdisjoint(tile.bits):
            early.append(tile)
        else:
            blocked.update(tile.bits)
            late.append(tile)
    return (*early, *late)


def _controlled_factor(
    bits: tuple[int, ...],
    indices: list[int],
    word: Groups,
    gates: tuple[Instruction, ...],
) -> bool:
    """A target-only unary or a same-direction control preserves both blocks."""
    return len(bits) == 2 and all(
        gates[i].matrix is None
        and not gates[i].metadata
        and (word[i] == bits[1:] or (word[i] == bits and is_controlled_pair(gates[i])))
        for i in indices
    )


def _mark_controlled(
    tile: Tile,
    group: tuple[int, ...],
    bits: list[tuple[int, ...]],
    controlled: set[int],
) -> Tile:
    """Preserve the control position after aligning parents with connectors."""
    if len(tile.bits) != 8:
        return tile
    if len(group) == 4 and controlled.issuperset(group):
        return replace(tile, controlled=True)
    if len(group) != 6 or not controlled.issuperset(group[4:]):
        return tile
    # Padded identities and dense parents lack a structural proof. In that
    # case only the connectors can use the block-diagonal implementation.
    mask = None
    if controlled.issuperset(group[:4]):
        mask = sum(
            1 << i for i, j in enumerate(group[:4]) if tile.bits[2 * i] != bits[j][0]
        )
    return replace(tile, controlled=True, parent_mask=mask)


def _compile(sweep: _ShardedForwardSweep, index: int) -> Partition:
    instructions = sweep.ir.instructions
    local = sweep.ir.n_wires - len(sweep.plan.sharded_qubits)
    operands = []
    for j in range(index, min(index + 512, len(instructions))):
        gate = instructions[j]
        if (j != index and j in sweep.swaps_before) or not is_matrix_gate(gate):
            break
        gate_bits = tuple(local - 1 - sweep.persistent_mapping[w] for w in gate.wires)
        if min(gate_bits) < 0:
            break
        operands.append(gate_bits)
    stop = index + len(operands)
    skip = Partition(max(index + 1, stop), ())
    word = tuple(operands)
    admitted = _admit(
        word, sweep.partition_width, tuple(g.name for g in instructions[index:stop])
    )
    if admitted is None:
        return skip
    overlap = (
        index in sweep.swaps_before
        and getattr(getattr(sweep, "last_exchange", None), "first_half", None)
        is not None
    )
    bits, groups, order = admitted
    pads: Groups = ()
    if sweep.partition_width == 8 and len(order) >= 2:
        axes = tuple(bits)
        if get_bool("FQ_STATEVECTOR_SHARD_COST", True):
            from flagquantum.simulation.statevector.triton.sharding import (
                missing_variants,
            )

            fusion = sweep.auto_layout and get_bool("FQ_STATEVECTOR_PLAN_FUSION", True)
            paths = fusion and get_bool("FQ_STATEVECTOR_SHARD_PATHS", True)
            model = ShardCost(
                local,
                local_replay=paths,
                state_dtype=getattr(torch, sweep.ir.dtype),
            )
            missing = missing_variants(sweep.matrices[index].device)
            order = min(
                _candidate_orders(axes, order),
                key=lambda groups: model.schedule(groups, axes, missing),
            )
            if fusion:
                from .schedule import fused_schedule

                order = fused_schedule(axes, order, model, missing)
                if paths:
                    from .multirank import _slot_policy
                    from .search import local_schedule

                    order, pads = local_schedule(
                        axes,
                        order,
                        model,
                        missing,
                        overlap=overlap
                        and _slot_policy(len(sweep.plan.sharded_qubits))[0],
                    )
        else:
            alternate = schedule(axes, 8, bridges=True)
            if len(alternate) < len(order):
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
    if pads:
        bits.extend(pads)
        neutral = torch.eye(4, device=identity.device, dtype=identity.dtype)
        factors.extend([neutral] * len(pads))
    tiles = tuple(_tile(g, bits, factors) for g in order)
    if pads and get_bool("FQ_STATEVECTOR_BRIDGE_SPECIALIZE", True):
        # Only planner-created identity indices may be omitted. Repeated
        # user matrices are real operations even when their pointers alias.
        tiles = tuple(
            (
                replace(
                    tile,
                    omitted=sum(
                        1 << i for i, j in enumerate(group) if j >= len(groups)
                    ),
                )
                if len(group) == 6
                else tile
            )
            for tile, group in zip(tiles, order, strict=True)
        )
    if sweep.partition_width == 8 and matrices[0].is_cuda:
        gates = instructions[index:stop]
        controlled = {
            j
            for j, indices in enumerate(groups)
            if _controlled_factor(bits[j], indices, word, gates)
        }
        tiles = tuple(
            _mark_controlled(tile, group, bits, controlled)
            for tile, group in zip(tiles, order, strict=True)
        )
    previous = getattr(sweep, "last_exchange", None)
    if overlap or (
        previous is not None
        and getattr(previous, "split", None) is not None
        and index == previous.swaps[0].before_instruction + previous.consumed
    ):
        tiles = _half_order(tiles, local - 1)
    return Partition(stop, tiles)


def _initial_x_basis(
    sweep: _ShardedForwardSweep, plan: Partition
) -> tuple[Tile, ...] | None:
    """Replace a long, entirely local zero-state prefix during literal replay binding."""
    from flagquantum.simulation.statevector.triton.sharding import (
        launch_shared_x_basis,
        launch_x_basis,
        recording,
        x_basis_available,
    )

    state = sweep.shard_state.amplitudes
    width = state.numel().bit_length() - 1
    batch = recording.get()
    if (
        batch is None
        or not batch.zero_start
        or sweep.partition_width != 8
        or not sweep.forward_only
        or not sweep.auto_layout
        or (
            sweep.world_size not in (2, 4)
            and not (sweep.world_size == 8 and sweep.local_projection is not None)
        )
        or sweep.local_world_size != sweep.world_size
        or 0 in sweep.swaps_before
        or sweep.persistent_mapping != list(range(sweep.ir.n_wires))
        or not 24 <= width <= 29
        or state.dtype != torch.complex64
        or not get_bool("FQ_STATEVECTOR_PLAN_FUSION", True)
    ):
        return None
    from flagquantum.simulation.statevector.x_basis import (
        hadamard_tiles,
        share_x_basis_phases,
        x_basis_factors,
        x_basis_program,
        x_basis_tiles,
    )

    gates = sweep.ir.instructions[: plan.stop]
    program = x_basis_program(gates, width)
    if program is None:
        return None
    # The writer is compute-bound for long angle lists. Require a margin
    # over four streaming Hadamard passes before replacing the original tiles.
    if len(plan.tiles) < 8 + (len(program.terms) + 7) // 8:
        return None
    if share_x_basis_phases(program, width):
        launch_x_basis = launch_shared_x_basis
    groups = x_basis_tiles(width)
    if not x_basis_available(state.device, groups, sweep.shard_functions):
        return None
    tiles = tuple(Tile(*entry) for entry in hadamard_tiles(state, groups))
    factors = x_basis_factors(program, gates, sweep.matrices)
    # Projection selects each rank's sector only after the common prefix.
    # The writer and its Hadamard passes must build that prefix on every rank.
    source_rank = 0 if sweep.local_projection is not None else sweep.rank
    if not launch_x_basis(state, factors, source_rank, sweep.shard_functions):
        return None
    sweep.kernel_dispatch_evidence.record(
        replace(sweep._local_1q, feature="local_x_basis")
    )
    return tiles if source_rank == 0 else ()


def try_partition(sweep: _ShardedForwardSweep, index: int) -> int | None:
    key = (index, sweep.partition_width)
    cache = sweep.layers.partitions
    if key not in cache:
        cache[key] = _compile(sweep, index)
    plan: Partition = cache[key]
    sweep.partition_end = plan.stop
    if not plan.tiles:
        return None
    state = sweep.shard_state.amplitudes
    decision = sweep._local_1q
    apply = _load_cataloged_tensor_kernel(decision.require_implementation())
    initial = (
        _initial_x_basis(sweep, plan) if index == 0 and len(plan.tiles) >= 9 else None
    )
    for tile in plan.tiles if initial is None else initial:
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
                tile_omitted=tile.omitted,
                tile_controlled=tile.controlled,
                tile_parent_mask=tile.parent_mask,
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
