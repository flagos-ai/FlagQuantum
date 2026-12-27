"""Local and rank-crossing fused segments for the forward sweep."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.runtime.executors.statevector.forward import (
    _cross_shard_cx_packing_enabled,
    _local_block_fusion_enabled,
    _local_block_fusion_width,
    _runtime_index_validation_enabled,
    _single_process_cpu_direct_enabled,
    _vectorized_local_diagonal_gate,
    _vectorized_local_gate,
    _vectorized_pair_exchange_gate,
    _vectorized_subgroup_exchange_gate,
)
from flagquantum.simulation.gate_matrix import (
    _tensor_product_matrices,
)
from flagquantum.simulation.kernels.dispatch import _load_cataloged_tensor_kernel
from flagquantum.simulation.statevector.adjoint import _is_diagonal_instruction

from ....simulation.kernels.native_cpu import (
    compact_cx_permutation_images,
    fused_compact_cx_gather_out,
    fused_cx_gather_out,
    fused_rotation_block_forward_,
    native_cpu_cx_gather_available,
    native_cpu_one_qubit_layer_available,
    use_compact_cpu_cx_mapping,
)
from ....simulation.kernels.native_cpu.rotation import (
    native_cpu_forward_rotation_tile_qubits,
)
from ....simulation.statevector import operations as _statevector_operations
from ....simulation.statevector.operations import (
    _apply_cx_sequence_gather,
    _cx_sequence_permutation_index,
)
from ....simulation.statevector.shard_operations import _sharded_phase_table
from .local_gate_dispatch import (
    _prefer_separate_local_gates,
    _streaming_shard,
)
from .program_cache import remap_instruction_qubits
from .sharded_fp64 import try_matrix as try_fp64
from .sharding.planning.policy import (
    is_controlled_pair,
    literal_control_pair,
)

if TYPE_CHECKING:
    from .forward_sweep import _ShardedForwardSweep


def _cx_segment(
    sweep: _ShardedForwardSweep,
    index: int,
    instruction: Instruction,
    touched: bool,
) -> int | None:
    """Fuse a contiguous run of local CX gates, or report it cannot."""

    cpu_gather = bool(
        sweep.local_compilation
        and sweep.world_size == 1
        and sweep.resolved_device.type == "cpu"
        and _single_process_cpu_direct_enabled()
    )
    if (
        sweep.cx_segment_scratch is not None
        or cpu_gather
        or (
            sweep.resolved_device.type == "cuda"
            and sweep.auto_cx_segment
            and sweep.cx_segment_decision.accelerated
        )
    ) and (instruction.name == "cx" and not touched):
        segment_wires = [instruction.wires]
        segment_cursor = index + 1
        while segment_cursor < len(sweep.ir.instructions):
            if sweep.auto_cx_segment and len(segment_wires) >= 512:
                break
            if sweep.swaps_before.get(segment_cursor):
                break
            candidate = sweep.ir.instructions[segment_cursor]
            if candidate.name != "cx" or (
                sweep.auto_cx_segment
                and (candidate.metadata or candidate.matrix is not None)
            ):
                break
            mapped = tuple(
                sweep.persistent_mapping[int(wire)] for wire in candidate.wires
            )
            if any(wire in sweep.plan.sharded_qubits for wire in mapped):
                break
            segment_wires.append(mapped)
            segment_cursor += 1
        if sweep.auto_cx_segment and (
            instruction.metadata or instruction.matrix is not None
        ):
            return None
        if len(segment_wires) > 1:
            if sweep.resolved_device.type == "cpu":
                previous = sweep.shard_state.amplitudes
                controls = tuple(wires[0] for wires in segment_wires)
                targets = tuple(wires[1] for wires in segment_wires)
                if native_cpu_cx_gather_available():
                    if sweep.cx_segment_scratch is None:
                        sweep.cx_segment_scratch = torch.empty_like(previous)
                    gathered = sweep.cx_segment_scratch
                    compact_applied = False
                    if use_compact_cpu_cx_mapping(sweep.plan.n_qubits):
                        images = compact_cx_permutation_images(
                            controls,
                            targets,
                            sweep.plan.n_qubits,
                        )
                        compact_applied = fused_compact_cx_gather_out(
                            previous,
                            images,
                            gathered,
                        )
                    if compact_applied:
                        sweep.cx_segment_scratch = previous
                    else:
                        index_table = _cx_sequence_permutation_index(
                            controls,
                            targets,
                            sweep.plan.n_qubits,
                            device=previous.device,
                            dtype=previous.dtype,
                        )
                        if fused_cx_gather_out(previous, index_table, gathered):
                            sweep.cx_segment_scratch = previous
                        else:
                            gathered = _apply_cx_sequence_gather(
                                previous,
                                controls,
                                targets,
                                sweep.plan.n_qubits,
                            )
                else:
                    gathered = _apply_cx_sequence_gather(
                        previous,
                        controls,
                        targets,
                        sweep.plan.n_qubits,
                    )
                sweep.shard_state = replace(sweep.shard_state, amplitudes=gathered)
                sweep.local_count += len(segment_wires)
                sweep.peak_scratch = max(
                    sweep.peak_scratch,
                    gathered.numel() * gathered.element_size(),
                )
                return segment_cursor
            from .sharding.execution.cx import try_network

            return try_network(sweep, index, segment_wires)
    return None


def _native_rotation_block(
    sweep: _ShardedForwardSweep,
    index: int,
    instruction: Instruction,
    touched: bool,
) -> int | None:
    """Apply consecutive local one-qubit groups in one native CPU block."""

    if not (
        sweep.local_compilation
        and sweep.world_size == 1
        and sweep.resolved_device.type == "cpu"
        and _single_process_cpu_direct_enabled()
        and len(instruction.wires) == 1
        and not touched
    ):
        return None

    block_wires: list[int] = []
    block_matrices: list[torch.Tensor] = []
    generic_layer = native_cpu_one_qubit_layer_available()
    if not generic_layer and instruction.name not in {"rx", "ry", "rz"}:
        return None
    max_block_wires = native_cpu_forward_rotation_tile_qubits(sweep.plan.n_qubits)
    cursor = index
    active_wire: int | None = None
    while cursor < len(sweep.ir.instructions):
        if sweep.swaps_before.get(cursor):
            break
        candidate = sweep.ir.instructions[cursor]
        if (
            len(candidate.wires) != 1
            or sweep.matrices[cursor].ndim != 2
            or (not generic_layer and candidate.name not in {"rx", "ry", "rz"})
        ):
            break
        wire = sweep.persistent_mapping[int(candidate.wires[0])]
        if wire in sweep.plan.sharded_qubits:
            break
        if wire == active_wire:
            block_matrices[-1] = _statevector_operations._compose_gate_matrices(
                (block_matrices[-1], sweep.matrices[cursor])
            )
        else:
            if wire in block_wires or len(block_wires) == max_block_wires:
                break
            block_wires.append(wire)
            block_matrices.append(sweep.matrices[cursor])
            active_wire = wire
        cursor += 1

    if (
        len(block_wires) < 2
        or (not generic_layer and cursor - index == len(block_wires))
        or any(matrix.ndim != 2 for matrix in block_matrices)
    ):
        return None
    matrices = torch.stack(block_matrices).contiguous()
    wires = torch.tensor(block_wires, dtype=torch.int64)
    if not fused_rotation_block_forward_(
        sweep.shard_state.amplitudes,
        matrices,
        wires,
        n_qubits=sweep.plan.n_qubits,
    ):
        return None
    sweep.local_count += cursor - index
    sweep.peak_scratch = max(
        sweep.peak_scratch,
        matrices.numel() * matrices.element_size()
        + wires.numel() * wires.element_size(),
    )
    return cursor


def _same_wire_fusion(
    sweep: _ShardedForwardSweep,
    index: int,
    instruction: Instruction,
    matrix: torch.Tensor,
    touched: bool,
) -> int | None:
    """Compose adjacent gates on one local qubit before scanning the state."""

    if not (
        sweep.local_compilation
        and _local_block_fusion_enabled()
        and len(instruction.wires) == 1
        and not touched
    ):
        return None
    wire = instruction.wires[0]
    matrices = [matrix]
    cursor = index + 1
    while cursor < len(sweep.ir.instructions):
        if sweep.swaps_before.get(cursor):
            break
        candidate = sweep.ir.instructions[cursor]
        if len(candidate.wires) != 1:
            break
        candidate_wire = sweep.persistent_mapping[int(candidate.wires[0])]
        if candidate_wire != wire:
            break
        matrices.append(sweep.matrices[cursor])
        cursor += 1
    if len(matrices) == 1:
        return None
    combined = _statevector_operations._compose_gate_matrices(matrices)
    if try_fp64(sweep, (wire,), combined, len(matrices)):
        return cursor
    sweep.shard_state, scratch = _vectorized_local_gate(
        sweep.shard_state,
        combined,
        (wire,),
        plan=sweep.plan,
        chunk_amplitudes=sweep.chunk_amplitudes,
        output=sweep.shard_state.amplitudes,
        local_1q=sweep._local_1q,
        kernel_dispatch_evidence=sweep.kernel_dispatch_evidence,
    )
    sweep.peak_scratch = max(sweep.peak_scratch, scratch)
    sweep.local_count += len(matrices)
    return cursor


def _shard_rotations(
    sweep: _ShardedForwardSweep, index: int, instruction: Instruction
) -> int | None:
    """Fuse a local run without crossing a layout swap or rank bit."""
    state = sweep.shard_state.amplitudes
    if (
        not sweep.shard_fusion
        or not sweep._local_1q.accelerated
        or _is_diagonal_instruction(instruction)
        or "FQ_STATEVECTOR_LOCAL_BLOCK_FUSION" in os.environ
    ):
        return None
    wires = [instruction.wires[0]]
    for cursor in range(index + 1, min(index + 4, len(sweep.ir.instructions))):
        item = sweep.ir.instructions[cursor]
        if (
            cursor in sweep.swaps_before
            or len(item.wires) != 1
            or _is_diagonal_instruction(item)
        ):
            break
        wire = sweep.persistent_mapping[item.wires[0]]
        if wire in wires or wire in sweep.plan.sharded_qubits:
            break
        wires.append(wire)
    if len(wires) < 2:
        return None
    width = 4 if len(wires) == 4 else 2
    local_bits = sweep.ir.n_wires - len(sweep.plan.sharded_qubits)
    following = tuple(
        (local_bits - 1 - wires[j], sweep.matrices[index + j]) for j in range(1, width)
    )
    if any(
        not m.is_contiguous() or m.shape != (2, 2)
        for m in sweep.matrices[index : index + width]
    ):
        return None
    apply = _load_cataloged_tensor_kernel(sweep._local_1q.require_implementation())
    apply(
        state,
        sweep.matrices[index],
        bit_position=local_bits - 1 - wires[0],
        following=following,
        output=state,
    )
    sweep.kernel_dispatch_evidence.record(
        replace(sweep._local_1q, feature=f"local_1q_block_{width}")
    )
    sweep.local_count += width
    sweep.peak_scratch = max(sweep.peak_scratch, state.numel() * state.element_size())
    return index + width


def _local_block_fusion(
    sweep: _ShardedForwardSweep,
    index: int,
    instruction: Instruction,
    matrix: torch.Tensor,
    touched: bool,
) -> int | None:
    """Fuse a run of adjacent local one-qubit gates, or report it cannot."""

    if (
        sweep.local_compilation
        and _local_block_fusion_enabled()
        and len(instruction.wires) == 1
        and not touched
    ):
        block_instructions = [instruction]
        block_matrices = [matrix]
        block_wires = [instruction.wires[0]]
        block_cursor = index + 1
        while block_cursor < min(
            index + _local_block_fusion_width(), len(sweep.ir.instructions)
        ):
            if sweep.swaps_before.get(block_cursor):
                break
            candidate_original = sweep.ir.instructions[block_cursor]
            if len(candidate_original.wires) != 1:
                break
            candidate_wire = sweep.persistent_mapping[int(candidate_original.wires[0])]
            if (
                candidate_wire in sweep.plan.sharded_qubits
                or candidate_wire in block_wires
            ):
                break
            block_instructions.append(
                remap_instruction_qubits(candidate_original, sweep.persistent_mapping)
            )
            block_matrices.append(sweep.matrices[block_cursor])
            block_wires.append(candidate_wire)
            block_cursor += 1
        if len(block_instructions) > 1:
            combined_pair = _tensor_product_matrices(block_matrices[:2])
            if try_fp64(sweep, tuple(block_wires[:2]), combined_pair, 2):
                return index + 2
            if (
                sweep.world_size > 1
                and sweep.local_output_in_place
                and _streaming_shard(tuple(sweep.shard_state.amplitudes.shape))
                and _prefer_separate_local_gates(len(block_matrices), sweep._local_1q)
                and not any(
                    _is_diagonal_instruction(item) for item in block_instructions
                )
            ):
                return None
            combined = _tensor_product_matrices(block_matrices)
            sweep.shard_state, scratch = _vectorized_local_gate(
                sweep.shard_state,
                combined,
                tuple(block_wires),
                plan=sweep.plan,
                chunk_amplitudes=sweep.chunk_amplitudes,
                output=sweep.shard_state.amplitudes,
                kernel_dispatch_evidence=sweep.kernel_dispatch_evidence,
            )
            sweep.peak_scratch = max(sweep.peak_scratch, scratch)
            sweep.local_count += len(block_instructions)
            return block_cursor
    return None


def _rank_controlled(
    sweep: _ShardedForwardSweep,
    qubits: tuple[int, ...],
    group: Sequence[Instruction],
    matrix: torch.Tensor,
) -> bool:
    """Apply a block diagonal in the rank bit to its local target."""
    sharded = sweep.plan.sharded_qubits
    if (
        len(qubits) != 2
        or qubits[0] not in sharded
        or qubits[1] in sharded
        or not all(
            is_controlled_pair(gate) or _is_diagonal_instruction(gate) for gate in group
        )
    ):
        return False
    shift = len(sharded) - 1 - sharded.index(qubits[0])
    offset = 2 * ((sweep.rank >> shift) & 1)
    if (
        offset == 0
        and sweep.local_output_in_place
        and all(literal_control_pair(gate) for gate in group)
        and _statevector_operations._can_update_pair_in_place(
            sweep.shard_state.amplitudes, matrix
        )
    ):
        # No amplitude pass is needed on the inactive rank. A diagonal
        # such as RZZ in the same region would still require its phase.
        sweep.local_count += len(group)
        sweep.peak_scratch = max(
            sweep.peak_scratch, sweep.shard_state.amplitudes.nbytes
        )
        return True
    # A strided view into a 4x4 gate is unsafe for flat kernel loads.
    block = matrix[offset : offset + 2, offset : offset + 2].contiguous()
    if sweep.product_order is not None and try_fp64(
        sweep, (qubits[1],), block, len(group)
    ):
        return True
    sweep.shard_state, scratch = _vectorized_local_gate(
        sweep.shard_state,
        block,
        (qubits[1],),
        plan=sweep.plan,
        chunk_amplitudes=sweep.chunk_amplitudes,
        output=sweep.shard_state.amplitudes if sweep.local_output_in_place else None,
        local_1q=sweep._local_1q,
        kernel_dispatch_evidence=sweep.kernel_dispatch_evidence,
    )
    sweep.peak_scratch = max(sweep.peak_scratch, scratch)
    sweep.local_count += len(group)
    return True


def _target_tail(
    sweep: _ShardedForwardSweep, index: int, cursor: int, qubits: tuple[int, ...]
) -> int | None:
    """Fold a target-only rotation into an adjacent controlled exchange."""
    gates = sweep.ir.instructions
    target = (gates[index].wires[1],)
    if (
        cursor == len(gates)
        or gates[cursor].wires != target
        or not sweep.forward_only
        or not sweep.local_output_in_place
        or _runtime_index_validation_enabled()
        or not _cross_shard_cx_packing_enabled()
        or not all(literal_control_pair(g) for g in gates[index:cursor])
        or all(_is_diagonal_instruction(g) for g in gates[index:cursor])
    ):
        return None
    state = sweep.shard_state.amplitudes
    if (
        not state.is_contiguous()
        or not _statevector_operations._can_update_pair_in_place(
            state, sweep.matrices[index]
        )
    ):
        return None
    stop = cursor
    while stop < len(gates) and gates[stop].wires == target:
        gate = gates[stop]
        if (
            sweep.swaps_before.get(stop)
            or gate.matrix is not None
            or gate.metadata
            or not all(type(v) in (int, float) for v in gate.params.values())
        ):
            return None
        stop += 1
    if all(_is_diagonal_instruction(g) for g in gates[cursor:stop]):
        return None
    if any(m.shape != (4, 4) for m in sweep.matrices[index:cursor]) or any(
        m.shape != (2, 2) for m in sweep.matrices[cursor:stop]
    ):
        return None
    matrix = _statevector_operations._compose_target_tail(
        sweep.matrices[index:cursor], sweep.matrices[cursor:stop]
    )
    sharded = sweep.plan.sharded_qubits
    control, rank_target = qubits
    stride = 0
    if control in sharded:
        bit = len(sharded) - 1 - sharded.index(control)
        offset = 2 * ((sweep.rank >> bit) & 1)
        matrix = matrix[offset : offset + 2, offset : offset + 2]
    else:
        stride = 1 << (sweep.plan.n_qubits - len(sharded) - 1 - control)
    sweep.shard_state, count, sent, scratch = _vectorized_pair_exchange_gate(
        sweep.shard_state,
        matrix,
        rank_target,
        plan=sweep.plan,
        chunk_amplitudes=sweep.chunk_amplitudes,
        process_group=sweep.process_group,
        workspace=sweep.exchange_workspace,
        pipeline=sweep.pipeline_pair_exchange,
        output=state,
        control_stride=stride,
    )
    diagonal = sum(_is_diagonal_instruction(g) for g in gates[index:stop])
    sweep.local_count += diagonal
    sweep.local_diagonal_count += diagonal
    sweep.distributed_count += stop - index - diagonal
    sweep.executed_distributed_segments += 1
    sweep.communication_count += count
    sweep.communication_bytes += sent
    sweep.fused_cross_shard_regions += 1
    sweep.fused_cross_shard_gate_count += stop - index
    sweep.peak_scratch = max(sweep.peak_scratch, scratch)
    return stop


def _cross_shard_fusion(
    sweep: _ShardedForwardSweep,
    index: int,
    instruction: Instruction,
    matrix: torch.Tensor,
    touched: bool,
    cursor: int,
) -> bool:
    """Apply a fused cross-shard region, or report it cannot."""

    if sweep.fuse_cross_shard_gates and touched and cursor - index > 1:
        group = sweep.ir.instructions[index:cursor]
        matrix = _statevector_operations._compose_gate_matrices(
            sweep.matrices[index:cursor]
        )
        diagonal_count = sum(_is_diagonal_instruction(item) for item in group)
        non_diagonal_count = len(group) - diagonal_count
        if non_diagonal_count == 0:
            sweep.shard_state, scratch = _vectorized_local_diagonal_gate(
                sweep.shard_state,
                matrix,
                instruction.wires,
                plan=sweep.plan,
                chunk_amplitudes=sweep.chunk_amplitudes,
                output=(
                    sweep.shard_state.amplitudes
                    if sweep.local_output_in_place
                    else None
                ),
            )
            sweep.local_count += len(group)
            sweep.local_diagonal_count += len(group)
        elif _rank_controlled(sweep, instruction.wires, group, matrix):
            sweep.local_diagonal_count += diagonal_count
            sweep.fused_cross_shard_regions += 1
            sweep.fused_cross_shard_gate_count += len(group)
            return True
        elif len(instruction.wires) == 1:
            sweep.shard_state, count, byte_count, scratch = (
                _vectorized_pair_exchange_gate(
                    sweep.shard_state,
                    matrix,
                    instruction.wires[0],
                    plan=sweep.plan,
                    chunk_amplitudes=sweep.chunk_amplitudes,
                    process_group=sweep.process_group,
                    workspace=sweep.exchange_workspace,
                    pipeline=sweep.pipeline_pair_exchange,
                    output=(
                        sweep.shard_state.amplitudes
                        if sweep.local_output_in_place
                        else None
                    ),
                )
            )
            sweep.local_count += diagonal_count
            sweep.local_diagonal_count += diagonal_count
            if count > 0:
                sweep.distributed_count += non_diagonal_count
                sweep.executed_distributed_segments += 1
            else:
                sweep.local_count += non_diagonal_count
            sweep.communication_count += count
            sweep.communication_bytes += byte_count
            sweep.fused_cross_shard_regions += 1
            sweep.fused_cross_shard_gate_count += len(group)
        else:
            sweep.shard_state, count, byte_count, scratch = (
                _vectorized_subgroup_exchange_gate(
                    sweep.shard_state,
                    matrix,
                    instruction.wires,
                    scale_inactive=diagonal_count > 0,
                    kernel_dispatch_evidence=sweep.kernel_dispatch_evidence,
                    inactive_identity=all(literal_control_pair(gate) for gate in group),
                    preserves_control=all(
                        is_controlled_pair(gate) or _is_diagonal_instruction(gate)
                        for gate in group
                    ),
                    plan=sweep.plan,
                    chunk_amplitudes=sweep.chunk_amplitudes,
                    process_group=sweep.process_group,
                    workspace=sweep.exchange_workspace,
                    pipeline=sweep.pipeline_pair_exchange,
                    output=(
                        sweep.shard_state.amplitudes
                        if sweep.local_output_in_place
                        else None
                    ),
                )
            )
            sweep.local_count += diagonal_count
            sweep.local_diagonal_count += diagonal_count
            if count > 0:
                sweep.distributed_count += non_diagonal_count
                sweep.executed_distributed_segments += 1
            else:
                sweep.local_count += non_diagonal_count
            sweep.communication_count += count
            sweep.communication_bytes += byte_count
            sweep.fused_cross_shard_regions += 1
            sweep.fused_cross_shard_gate_count += len(group)
        sweep.peak_scratch = max(sweep.peak_scratch, scratch)
        return True
    return False


def _phase_group(
    sweep: _ShardedForwardSweep, index: int
) -> tuple[list[tuple[torch.Tensor, tuple[int, ...]]], tuple[int, ...]] | None:
    """Stop at layout changes, tensor parameters or the compact table limit."""
    local = sweep.plan.n_qubits - len(sweep.plan.sharded_qubits)
    axes: set[int] = set()
    gates: list[tuple[torch.Tensor, tuple[int, ...]]] = []
    for cursor in range(index, min(index + 32, len(sweep.ir.instructions))):
        gate = sweep.ir.instructions[cursor]
        matrix = sweep.matrices[cursor]
        if (
            (cursor != index and sweep.swaps_before.get(cursor))
            or matrix.ndim != 2
            or gate.metadata
            or not _is_diagonal_instruction(gate)
            or not all(type(v) in (int, float) for v in gate.params.values())
        ):
            break
        wires = tuple(sweep.persistent_mapping[q] for q in gate.wires)
        expanded = axes.union(q for q in wires if q < local)
        if len(expanded) > sweep.phase_width or len(set(wires)) != len(wires):
            break
        axes = expanded
        gates.append((matrix, wires))
    if len(gates) < 4:
        return None
    return gates, tuple(sorted(axes))


def _phase_block(sweep: _ShardedForwardSweep, index: int) -> int | None:
    """Reuse only literal phase tables with fixed physical ownership."""
    state = sweep.shard_state.amplitudes
    bits = len(sweep.plan.sharded_qubits)
    rank = sweep.shard_state.rank
    n = sweep.plan.n_qubits
    key = (rank, index, sweep.phase_width)
    tables = sweep.layers.phase_tables
    cacheable = sweep.local_phases and sweep.persistent_plan is None
    saved = tables.get(key) if cacheable else None
    if saved is None:
        group = _phase_group(sweep, index)
        if group is None:
            return None
        gates, positions = group
        count = len(gates)
        if cacheable and len(tables) < 64:
            phases = _sharded_phase_table(
                state, gates, positions, n_qubits=n, rank_bits=bits, rank=rank
            )
            saved = tables[key] = count, positions, phases
        else:
            scratch = _statevector_operations._apply_sharded_phase_block(
                state, gates, positions, n_qubits=n, rank_bits=bits, rank=rank
            )
    if saved is not None:
        count, positions, phases = saved
        _statevector_operations._apply_sharded_diagonal(
            state,
            phases,
            positions,
            n_qubits=n,
            rank_bits=bits,
            rank=rank,
            output=state,
        )
        scratch = state.nbytes + phases.nbytes
    sweep.peak_scratch = max(sweep.peak_scratch, scratch)
    sweep.local_count += count
    sweep.local_diagonal_count += count
    return index + count


def _diagonal(
    sweep: _ShardedForwardSweep,
    index: int,
    instruction: Instruction,
    matrix: torch.Tensor,
) -> bool:
    """Apply a diagonal gate locally, or report it cannot."""

    if _is_diagonal_instruction(instruction):
        if try_fp64(sweep, instruction.wires, matrix, diagonal=True):
            return True
        sweep.shard_state, scratch = _vectorized_local_diagonal_gate(
            sweep.shard_state,
            matrix,
            instruction.wires,
            plan=sweep.plan,
            chunk_amplitudes=sweep.chunk_amplitudes,
            output=(
                sweep.shard_state.amplitudes if sweep.local_output_in_place else None
            ),
        )
        sweep.peak_scratch = max(sweep.peak_scratch, scratch)
        sweep.local_count += 1
        sweep.local_diagonal_count += 1
        return True
    return False
