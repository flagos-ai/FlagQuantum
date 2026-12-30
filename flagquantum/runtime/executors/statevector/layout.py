"""Persistent logical-to-physical qubit layouts for sharded statevectors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import CircuitIR, ensure_circuit_ir
from flagquantum.runtime.distributed.scope_state import _group_global_rank
from flagquantum.simulation.kernels.catalog import KernelImplementation
from flagquantum.simulation.kernels.dispatch import _load_cataloged_tensor_kernel


@dataclass(frozen=True)
class StatevectorLayoutSwap:
    """Exchange one local and one rank-address bit without restoring the layout."""

    before_instruction: int
    local_logical_qubit: int
    sharded_logical_qubit: int
    local_physical_qubit: int
    sharded_physical_qubit: int


@dataclass(frozen=True)
class StatevectorLayoutSegment:
    """A maximal instruction interval sharing one persistent qubit layout."""

    start_instruction: int
    stop_instruction: int
    logical_to_physical: tuple[int, ...]


@dataclass(frozen=True)
class PersistentStatevectorLayoutPlan:
    """Belady-style qubit residency plan for distributed statevector execution."""

    n_qubits: int
    rank_bits: int
    initial_logical_to_physical: tuple[int, ...]
    final_logical_to_physical: tuple[int, ...]
    swaps: tuple[StatevectorLayoutSwap, ...]
    segments: tuple[StatevectorLayoutSegment, ...]
    baseline_communication_gate_count: int

    @property
    def layout_swap_count(self) -> int:
        return len(self.swaps)

    @property
    def estimated_communication_event_reduction(self) -> int:
        return self.baseline_communication_gate_count - self.layout_swap_count


def _local_bit_view(
    amplitudes: torch.Tensor,
    *,
    bit_position: int,
    bit_value: int,
) -> torch.Tensor:
    inner = 1 << bit_position
    outer = amplitudes.shape[-1] // (inner << 1)
    return amplitudes.reshape(amplitudes.shape[0], outer, 2, inner)[:, :, bit_value, :]


def distributed_swap_rank_local_bits(
    amplitudes: torch.Tensor,
    *,
    rank: int,
    n_qubits: int,
    rank_bits: int,
    local_physical_qubit: int,
    sharded_physical_qubit: int,
    process_group: Any | None = None,
    output: torch.Tensor | None = None,
    send_buffer: torch.Tensor | None = None,
    receive_buffer: torch.Tensor | None = None,
    collective_slots: torch.Tensor | None = None,
    fused_gate: tuple[torch.Tensor, KernelImplementation] | None = None,
    tag: int = 0,
    pipeline: bool = False,
) -> tuple[torch.Tensor, int, int]:
    """Persistently transpose one rank-address bit with one local index bit.

    Exactly half of the local shard is sent to the rank whose selected address
    bit differs.  The returned storage uses the transposed physical layout.
    """

    if amplitudes.ndim != 2:
        raise ValueError("statevector amplitudes must have shape [batch, local]")
    if rank_bits < 1 or rank_bits >= n_qubits:
        raise ValueError("rank_bits must leave at least one local qubit")
    local_limit = n_qubits - rank_bits
    if not 0 <= local_physical_qubit < local_limit:
        raise ValueError("local_physical_qubit is not a local index bit")
    if not local_limit <= sharded_physical_qubit < n_qubits:
        raise ValueError("sharded_physical_qubit is not a rank-address bit")
    if fused_gate is not None:
        if output is None or output.data_ptr() != amplitudes.data_ptr():
            raise ValueError("fused transpose gate currently requires in-place output")
        fused_matrix, implementation = fused_gate
        apply_transpose = _load_cataloged_tensor_kernel(implementation)

    local_bit_position = n_qubits - local_physical_qubit - 1 - rank_bits
    rank_bit_position = n_qubits - sharded_physical_qubit - 1
    rank_mask = 1 << rank_bit_position
    rank_value = (rank >> rank_bit_position) & 1
    peer = rank ^ rank_mask
    global_peer = _group_global_rank(process_group, peer)
    send_value = 1 - rank_value
    send_view = _local_bit_view(
        amplitudes, bit_position=local_bit_position, bit_value=send_value
    )
    if send_buffer is None:
        send = send_view.contiguous()
    else:
        if (
            send_buffer.numel() != send_view.numel()
            or send_buffer.dtype != send_view.dtype
        ):
            raise ValueError("send_buffer must match the packed half-shard")
        send = send_buffer.reshape_as(send_view)
    # Copy the retained half while P2P is pending. A fresh result keeps
    # this write disjoint from the send and receive buffers even for
    # strided sectors. Only contiguous sectors can receive in place.
    copy_retained = (
        output is None
        and receive_buffer is None
        and collective_slots is None
        and amplitudes.is_contiguous()
        and not amplitudes.requires_grad
    )
    direct_output = copy_retained and send_view.is_contiguous()
    result = torch.empty_like(amplitudes) if output is None else output
    if direct_output:
        received = _local_bit_view(
            result, bit_position=local_bit_position, bit_value=send_value
        )
    else:
        received = torch.empty_like(send) if receive_buffer is None else receive_buffer
    if (
        received.numel() != send.numel()
        or received.dtype != send.dtype
        or received.data_ptr() == send.data_ptr()
    ):
        raise ValueError(
            "receive_buffer must match and not alias the packed half-shard"
        )
    received = received.reshape_as(send)
    transferred_bytes = send.numel() * send.element_size()
    parts = 1
    if (
        pipeline
        and send_buffer is not None
        and receive_buffer is not None
        and amplitudes.shape[0] == 1
        and amplitudes.is_contiguous()
        and send.is_contiguous()
        and received.is_contiguous()
        and fused_gate is not None
        and transferred_bytes >= 128 << 20
    ):
        # A block must contain both members of every local butterfly.
        outer = send_view.shape[1]
        parts = 2 if outer % 2 == 0 else 1
    # A contiguous send view remains live and unmodified through wait().
    # Keep the exact slot pointers for the in-place AllGather protocol.
    direct_send = (
        send_buffer is not None
        and collective_slots is None
        and send_view.is_contiguous()
        and not send_view.is_conj()
        and not send_view.is_neg()
        and not send_view.requires_grad
        and received.untyped_storage().data_ptr()
        != amplitudes.untyped_storage().data_ptr()
    )
    if direct_send:
        send = send_view
    sources = send.chunk(parts, 1) if parts > 1 else (send,)
    targets = received.chunk(parts, 1) if parts > 1 else (received,)
    blocks = result.chunk(parts, 1) if parts > 1 else (result,)
    pending: list[list[dist.Work]] = []
    # NCCL enqueues on its communication stream. Post disjoint slices before
    # adding any compute-stream wait so the next receive can run during Triton.
    views = send_view.chunk(parts, 1) if parts > 1 else (send_view,)
    for source, target, view in zip(sources, targets, views, strict=True):
        if send_buffer is not None and not direct_send:
            source.copy_(view)
        if collective_slots is not None:
            # NCCL in-place AllGather reads rank r from output slot r.
            # Both ranks participate in the same layout swap. The opposite
            # slot is the existing receive buffer, with no third allocation.
            if (
                rank_bits != 1
                or parts != 1
                or rank not in (0, 1)
                or collective_slots.shape != (2, source.numel())
                or not collective_slots.is_contiguous()
                or collective_slots.dtype != source.dtype
                or collective_slots[rank].data_ptr() != source.data_ptr()
                or collective_slots[1 - rank].data_ptr() != target.data_ptr()
            ):
                raise ValueError("invalid two-rank layout slots")
            packed = torch.view_as_real(collective_slots).flatten()
            all_gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            all_gather(packed, packed.chunk(2)[rank], group=process_group)
            pending.append([])
            continue
        operations = [
            dist.P2POp(dist.isend, source, global_peer, process_group, tag),
            dist.P2POp(dist.irecv, target, global_peer, process_group, tag),
        ]
        pending.append(dist.batch_isend_irecv(operations))
    if copy_retained:
        _local_bit_view(
            result, bit_position=local_bit_position, bit_value=rank_value
        ).copy_(
            _local_bit_view(
                amplitudes, bit_position=local_bit_position, bit_value=rank_value
            )
        )
    for block, incoming, requests in zip(blocks, targets, pending, strict=True):
        for request in requests:
            request.wait()
        if direct_output:
            continue
        if fused_gate is not None:
            apply_transpose(
                block,
                incoming,
                fused_matrix,
                bit_position=local_bit_position,
                exchanged_bit_value=send_value,
            )
        else:
            if not copy_retained and result.data_ptr() != amplitudes.data_ptr():
                result.copy_(amplitudes)
            _local_bit_view(
                result, bit_position=local_bit_position, bit_value=send_value
            ).copy_(received)
    return result, parts, transferred_bytes


def _next_use(
    instructions: Sequence[Any],
    *,
    after: int,
    logical_qubit: int,
) -> int:
    for index in range(after + 1, len(instructions)):
        if logical_qubit in instructions[index].wires:
            return index
    return len(instructions) + logical_qubit


def schedule_statevector_dependency_dag(
    circuit_or_ir: Any,
    *,
    world_size: int,
) -> CircuitIR:
    """List-schedule independent gates to keep the active qubit set resident.

    Instructions that share a qubit retain their original relative order.
    Instructions with no dependency path between them act on disjoint qubits and
    therefore commute, so the scheduler may choose among them without changing
    circuit semantics.  The ready instruction touching the fewest rank-address
    qubits is emitted first while a lightweight residency model follows the
    selected order.

    This is deliberately topology-agnostic: it improves alternating matchings,
    sparse ansatzes, and other dependency DAGs without recognizing workload
    names or gate patterns.
    """

    ir: CircuitIR = ensure_circuit_ir(circuit_or_ir)
    if ir.metadata.get("statevector_dependency_scheduled", False):
        return ir
    if world_size <= 1 or world_size & (world_size - 1):
        return ir
    rank_bits = world_size.bit_length() - 1
    if rank_bits >= ir.n_wires or len(ir.instructions) < 2:
        return ir

    instructions = ir.instructions
    instruction_count = len(instructions)
    per_qubit: list[list[int]] = [[] for _ in range(ir.n_wires)]
    for index, instruction in enumerate(instructions):
        for qubit in instruction.wires:
            per_qubit[int(qubit)].append(index)
    cursors = [0] * ir.n_wires
    scheduled: list[Any] = []
    sharded_positions = frozenset(range(ir.n_wires - rank_bits, ir.n_wires))
    mapping = list(range(ir.n_wires))

    def is_ready(index: int) -> bool:
        return all(
            per_qubit[int(qubit)][cursors[int(qubit)]] == index
            for qubit in instructions[index].wires
        )

    def pending_use(logical_qubit: int) -> int:
        cursor = cursors[logical_qubit]
        uses = per_qubit[logical_qubit]
        return uses[cursor] if cursor < len(uses) else instruction_count + logical_qubit

    # Only the next use of an advanced qubit can become ready. Recompute
    # priorities within the frontier because residency changes after swaps.
    ready = {index for index in range(instruction_count) if is_ready(index)}
    while len(scheduled) < instruction_count:
        if not ready:
            raise RuntimeError("statevector dependency scheduler reached a cycle")
        index = min(
            ready,
            key=lambda candidate: (
                sum(
                    mapping[int(qubit)] in sharded_positions
                    for qubit in instructions[candidate].wires
                ),
                candidate,
            ),
        )
        requested = {int(qubit) for qubit in instructions[index].wires}
        while True:
            missing = [
                qubit for qubit in requested if mapping[qubit] in sharded_positions
            ]
            if not missing:
                break
            sharded_logical = min(missing, key=pending_use)
            residents = [
                qubit
                for qubit in range(ir.n_wires)
                if mapping[qubit] not in sharded_positions and qubit not in requested
            ]
            if not residents:
                break
            local_logical = max(residents, key=pending_use)
            mapping[local_logical], mapping[sharded_logical] = (
                mapping[sharded_logical],
                mapping[local_logical],
            )
        scheduled.append(instructions[index])
        ready.remove(index)
        for qubit in requested:
            cursors[qubit] += 1
            if cursors[qubit] < len(per_qubit[qubit]):
                successor = per_qubit[qubit][cursors[qubit]]
                if is_ready(successor):
                    ready.add(successor)

    reordered = tuple(scheduled)
    return replace(
        ir,
        instructions=reordered,
        metadata={
            **ir.metadata,
            "statevector_dependency_scheduled": True,
            "statevector_dependency_schedule_changed": reordered != instructions,
        },
    )


def plan_persistent_statevector_layout(
    circuit_or_ir: Any,
    *,
    world_size: int,
    initial_logical_to_physical: Sequence[int] | None = None,
) -> PersistentStatevectorLayoutPlan:
    """Keep requested qubits local using farthest-next-use residency replacement.

    Rank-address positions form the non-resident set.  When an instruction needs
    a non-resident logical qubit, one resident qubit not used by that instruction
    is evicted.  The new layout remains active for following instructions.
    """

    ir: CircuitIR = ensure_circuit_ir(circuit_or_ir)
    if world_size < 1 or world_size & (world_size - 1):
        raise ValueError(
            "persistent statevector layouts require power-of-two world_size"
        )
    rank_bits = world_size.bit_length() - 1
    if rank_bits >= ir.n_wires:
        raise ValueError("world_size must leave at least one local statevector qubit")
    initial = tuple(
        range(ir.n_wires)
        if initial_logical_to_physical is None
        else map(int, initial_logical_to_physical)
    )
    if tuple(sorted(initial)) != tuple(range(ir.n_wires)):
        raise ValueError("initial_logical_to_physical must be a qubit permutation")

    sharded_positions = frozenset(range(ir.n_wires - rank_bits, ir.n_wires))
    mapping = list(initial)
    baseline = sum(
        any(mapping[int(qubit)] in sharded_positions for qubit in instruction.wires)
        for instruction in ir.instructions
    )
    swaps: list[StatevectorLayoutSwap] = []
    segments: list[StatevectorLayoutSegment] = []
    segment_start = 0
    segment_layout = tuple(mapping)

    for index, instruction in enumerate(ir.instructions):
        requested = {int(qubit) for qubit in instruction.wires}
        while True:
            missing = [
                qubit for qubit in requested if mapping[qubit] in sharded_positions
            ]
            if not missing:
                break
            sharded_logical = min(
                missing,
                key=lambda qubit: _next_use(
                    ir.instructions, after=index, logical_qubit=qubit
                ),
            )
            residents = [
                qubit
                for qubit in range(ir.n_wires)
                if mapping[qubit] not in sharded_positions and qubit not in requested
            ]
            if not residents:
                # A gate wider than local capacity cannot be made entirely local.
                break
            local_logical = max(
                residents,
                key=lambda qubit: _next_use(
                    ir.instructions, after=index, logical_qubit=qubit
                ),
            )
            if segment_start < index:
                segments.append(
                    StatevectorLayoutSegment(segment_start, index, segment_layout)
                )
            local_physical = mapping[local_logical]
            sharded_physical = mapping[sharded_logical]
            swaps.append(
                StatevectorLayoutSwap(
                    before_instruction=index,
                    local_logical_qubit=local_logical,
                    sharded_logical_qubit=sharded_logical,
                    local_physical_qubit=local_physical,
                    sharded_physical_qubit=sharded_physical,
                )
            )
            mapping[local_logical], mapping[sharded_logical] = (
                sharded_physical,
                local_physical,
            )
            segment_start = index
            segment_layout = tuple(mapping)

    if segment_start < len(ir.instructions):
        segments.append(
            StatevectorLayoutSegment(
                segment_start, len(ir.instructions), segment_layout
            )
        )
    return PersistentStatevectorLayoutPlan(
        n_qubits=ir.n_wires,
        rank_bits=rank_bits,
        initial_logical_to_physical=initial,
        final_logical_to_physical=tuple(mapping),
        swaps=tuple(swaps),
        segments=tuple(segments),
        baseline_communication_gate_count=baseline,
    )


__all__ = (
    "PersistentStatevectorLayoutPlan",
    "StatevectorLayoutSegment",
    "StatevectorLayoutSwap",
    "distributed_swap_rank_local_bits",
    "plan_persistent_statevector_layout",
    "schedule_statevector_dependency_dag",
)
