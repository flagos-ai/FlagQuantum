"""Preparation for literal rotations and two-rank shard exchanges."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from flagquantum.runtime.distributed.scope_state import (
    _resolve_process_group,
    has_active_distributed_context,
)
from flagquantum.simulation.gate_matrix import _PARAMETER_BATCH_WINDOW, gate_matrix
from flagquantum.simulation.statevector.operations import _instruction_matrix

from ...environment import get_bool
from .cache import recent

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.simulation.statevector.triton.sharding import Batch

    from ...forward_sweep import _ShardedForwardSweep
    from ...kernel_dispatch import KernelDecision
    from ..communication.exchange import Exchange
    from ..communication.hierarchical import HierarchicalExchange
    from ..communication.joint import JointExchange
    from .graph import ShardGraph
    from .prefix import InitialSectors, LocalProjection
    from .regions import Regions


def exchange_buffers(
    sweep: _ShardedForwardSweep,
    slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    state = sweep.shard_state.amplitudes
    from ..communication.joint import compact_joint_buffers

    reserved = getattr(sweep, "joint_reservation", None)
    if reserved is not None:
        return reserved[0], reserved[1], None
    divisor = 4 if sweep.auto_layout and compact_joint_buffers(sweep) else 2
    shape = (state.shape[0], state.shape[1] // divisor)
    if (
        sweep.auto_layout
        and sweep.world_size == 2
        and hasattr(dist, "all_gather_single")
        and get_bool("FQ_STATEVECTOR_SHARD_COLLECTIVE", True)
        and not get_bool("FQ_STATEVECTOR_OVERLAP_TRANSPOSE", False)
    ):
        if slots is None:
            slots = state.new_empty((2, state.numel() // 2))
        return slots[sweep.rank].view(shape), slots[1 - sweep.rank].view(shape), slots
    if (
        sweep.auto_layout
        and sweep.world_size == 8
        and state.is_cuda
        and state.shape == (1, 1 << 23)
        and state.dtype == torch.complex64
        and sweep.local_world_size == 4
        and sweep.forward_only
        and get_bool("FQ_STATEVECTOR_SECTOR_COPY", True)
    ):
        # The two half-shard views still serve ordinary boundaries.
        sweep.joint_staging = torch.empty_like(state)
        send, receive = sweep.joint_staging.chunk(2, dim=1)
        return send, receive, None
    return state.new_empty(shape), state.new_empty(shape), None


def literal_matrices(
    instructions: tuple[Instruction, ...],
    device: torch.device,
    *,
    dtype: torch.dtype = torch.complex64,
) -> tuple[torch.Tensor, ...]:
    """Build each family of scalar rotations with one batched operator call."""
    if dtype not in (torch.complex64, torch.complex128):
        raise ValueError("literal matrix dtype must be complex64 or complex128")
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    if _PARAMETER_BATCH_WINDOW.get() is not None:
        return ()
    groups: dict[tuple[str, str], list[int]] = {}
    for i, gate in enumerate(instructions):
        if (
            gate.name in {"rx", "ry", "rz", "crx", "cry", "crz", "rxx", "ryy", "rzz"}
            and gate.matrix is None
            and not gate.metadata
            and len(gate.params) == 1
        ):
            key, value = next(iter(gate.params.items()))
            if type(value) in (int, float):
                groups.setdefault((gate.name, key), []).append(i)
    matrices: dict[int, torch.Tensor] = {}
    for (_, key), indices in groups.items():
        if len(indices) < 2:
            continue
        angles = torch.tensor(
            [instructions[i].params[key] for i in indices],
            dtype=real_dtype,
            device=device,
        )
        entry = replace(instructions[indices[0]], params={key: angles})
        batch = gate_matrix(entry, bsz=len(indices), device=device, dtype=dtype)
        matrices.update(zip(indices, batch.contiguous().unbind(), strict=True))
    if not matrices:
        return ()
    # Fixed controlled gates depend on operand order only at application
    # time. Resolve each matrix once per preparation, device and dtype.
    constants: dict[str, torch.Tensor] = {}
    for i, g in enumerate(instructions):
        if i in matrices:
            continue
        fixed = (
            g.name in {"cx", "cz"}
            and len(g.wires) == 2
            and not g.params
            and not g.metadata
            and g.matrix is None
        )
        if fixed and g.name in constants:
            matrices[i] = constants[g.name]
        else:
            matrices[i] = _instruction_matrix(g, device=device, dtype=dtype)
            if fixed:
                constants[g.name] = matrices[i]
    return tuple(matrices[i] for i in range(len(instructions)))


@dataclass(frozen=True)
class Step:
    stop: int
    batch: Batch
    evidence: tuple[tuple[KernelDecision, int], ...]


@dataclass
class Replay:
    key: tuple[object, ...]
    steps: dict[int, Step] = field(default_factory=dict)
    exchanges: dict[
        int, Exchange | HierarchicalExchange | JointExchange | LocalProjection
    ] = field(default_factory=dict)
    tails: dict[int, Step] = field(default_factory=dict)
    graph: ShardGraph | None = None
    rank: int = 0
    skip_regions: bool = False
    graph_eligible: bool = True
    regions: Regions | None = None
    graph_replays: int = 0
    complete: bool = False
    incomplete: list[tuple[int, str]] = field(default_factory=list)
    cz: dict[int, tuple[int, ...] | None] = field(default_factory=dict)
    count_checks: dict[str, int] = field(default_factory=dict)
    initial_sectors: InitialSectors | None = None


def reuse_segment(sweep: _ShardedForwardSweep, length: int) -> bool:
    """A short CX network may reuse a buffer and a generic precompiled kernel."""
    if length < 2 or not sweep.auto_layout or sweep.cx_segment_scratch is None:
        return False
    from flagquantum.simulation.statevector.triton.sharding import resolve_shard_kernel

    return (
        resolve_shard_kernel(
            sweep.cx_segment_scratch.device, "shard-network", sweep.shard_functions
        )
        is not None
    )


def _initialize_prefix(
    sweep: _ShardedForwardSweep, sectors: InitialSectors | None
) -> None:
    if sectors is not None:
        sectors.write(sweep)
    elif getattr(sweep, "local_projection", None) is not None:
        # All ranks start the local computation at the same basis vector.
        sweep.shard_state.amplitudes[:, 0].fill_(1)


def run_steps(sweep: _ShardedForwardSweep) -> None:
    if sweep.auto_layout:
        key = _key(sweep)
        plan = sweep.layers.replay
        if plan is not None and plan.key != key:
            plan = None
        from .graph import prepare_storage, try_graph
        from .prefix import initial_sectors

        # A local replay miss must make the same communication decision
        # as a cache hit on a peer. Select before voting for graph reuse.
        sectors = initial_sectors(sweep) if plan is None else plan.initial_sectors
        if sectors is not None:
            del sweep.swaps_before[sectors.stop]

        if try_graph(sweep, plan):
            return
        if sweep.borrowed_graph:
            # A changed key, group or a missed vote invalidates borrowed storage.
            prepare_storage(sweep, fresh=True)
        if key is not None:
            if plan is None:
                plan = Replay(key, rank=sweep.rank, initial_sectors=sectors)
                # Only amortize speculative loads on long, single-node sweeps.
                if (
                    sweep.world_size == sweep.local_world_size == 8
                    and sweep.ir.n_wires == 32
                    and len(sweep.ir.instructions) >= 1024
                    and sweep.forward_only
                    and sweep.swaps_before
                    and sweep.shard_state.amplitudes.dtype == torch.complex64
                ):
                    from flagquantum.simulation.statevector.triton.sharding import (
                        prepare_shard_kernels,
                    )

                    prepare_shard_kernels(
                        sweep.shard_state.amplitudes.device, sweep.shard_functions
                    )
                _record(sweep, plan)
                expected_communication = sum(
                    map(len, sweep.swaps_before.values())
                ) + sum(
                    x.parts - len(sweep.swaps_before[i])
                    for i, x in plan.exchanges.items()
                )
                plan.count_checks = {
                    "local_count": sweep.local_count,
                    "instruction_count": len(sweep.ir.instructions),
                    "local_diagonal_count": sweep.local_diagonal_count,
                    "distributed_count": sweep.distributed_count,
                    "communication_count": sweep.communication_count,
                    "expected_communication_count": expected_communication,
                }
                if sweep.local_count != len(sweep.ir.instructions):
                    plan.incomplete.append((-1, "local_count_mismatch"))
                if sweep.local_diagonal_count != len(plan.cz):
                    plan.incomplete.append((-1, "local_diagonal_count_nonzero"))
                if sweep.distributed_count != 0:
                    plan.incomplete.append((-1, "distributed_count_nonzero"))
                if sweep.communication_count != expected_communication:
                    plan.incomplete.append((-1, "communication_count_mismatch"))
                plan.complete = (
                    plan.complete
                    and sweep.local_count == len(sweep.ir.instructions)
                    and sweep.local_diagonal_count == len(plan.cz)
                    and sweep.distributed_count == 0
                    and sweep.communication_count
                    == sum(map(len, sweep.swaps_before.values()))
                    + sum(
                        x.parts - len(sweep.swaps_before[i])
                        for i, x in plan.exchanges.items()
                    )
                )
                sweep.layers.replay = plan
            else:
                from flagquantum.compute.local.pytorch import cuda_current_stream
                from flagquantum.simulation.statevector.triton import artifacts as aot

                device = sweep.shard_state.amplitudes.device
                with aot.active_context(device, initialize=False):
                    _execute(sweep, plan, cuda_current_stream(device).cuda_stream)
            return
        _initialize_prefix(sweep, sectors)
    while sweep.index < len(sweep.ir.instructions):
        sweep.index = sweep.step(sweep.index)


def _key(sweep: _ShardedForwardSweep) -> tuple[object, ...] | None:
    if (
        not sweep.partition_width
        or recent.entry is None
        or recent.entry[1].layers is not sweep.layers
        or not get_bool("FQ_STATEVECTOR_SHARD_REPLAY", True)
    ):
        return None
    from flagquantum.compute.local.pytorch import cuda_current_stream
    from flagquantum.simulation.statevector.triton.sharding import replay_identity

    from ..communication.hierarchical import (
        configured_cross_dtype,
        configured_cross_scale,
        configured_dynamic_int8,
        configured_dynamic_int8_block_size,
    )
    from ..communication.topology import joint_mode, joint_pipeline

    device = sweep.shard_state.amplitudes.device
    identity = replay_identity(device)
    if identity is None:
        return None
    group = _resolve_process_group(sweep.process_group)
    if group is None and has_active_distributed_context():
        return None
    if group is None:
        group = dist.group.WORLD
    directory, context = identity
    state_dtype = sweep.shard_state.amplitudes.dtype
    configured = configured_cross_dtype(state_dtype)
    cross_dtype = str(configured).removeprefix("torch.")
    cross_scale = str(configured_cross_scale(configured))
    return (
        directory,
        context,
        cuda_current_stream(device),
        sweep.rank,
        sweep.partition_width,
        state_dtype,
        sweep.layer_options,
        sweep._local_1q,
        sweep._local_cx,
        sweep.cx_segment_decision,
        sweep.auto_cx_segment,
        sweep.exchange_buffer_bytes,
        getattr(sweep, "joint_reservation", None) is not None,
        sweep.layout_slots is not None,
        get_bool("FQ_STATEVECTOR_SHARD_PIPELINE", False),
        joint_mode(),
        joint_pipeline(
            two_by_two=sweep.world_size == 4 and sweep.local_world_size == 2,
            dtype=state_dtype,
        ),
        # Forced pipelining can change peer order even when auto enables it.
        "FQ_STATEVECTOR_JOINT_PIPELINE" in os.environ,
        get_bool("FQ_STATEVECTOR_SECTOR_COPY", True),
        group,
        get_bool("FQ_STATEVECTOR_TRITON_TRANSPOSE_1Q", True),
        os.getenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS"),
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", True),
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_PIPELINE", True),
        get_bool("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", False),
        get_bool("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", True),
        cross_dtype,
        cross_scale,
        configured_dynamic_int8(),
        str(configured_dynamic_int8_block_size()),
        os.getenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", "int8").strip().lower(),
    )


def _is_sharded_control_noop(sweep: _ShardedForwardSweep, index: int) -> bool:
    """Whether a zero-command gate is identity on this rank."""
    if os.getenv("FQ_STATEVECTOR_CROSS_SHARD_CX_PACK", "1").strip().lower() not in {
        "1",
        "true",
        "on",
        "yes",
    }:
        return False
    try:
        instructions = sweep.ir.instructions
        mapping = sweep.persistent_mapping
        sharded = sweep.plan.sharded_qubits
        rank = int(sweep.rank)
    except AttributeError:
        return False
    if not 0 <= index < len(instructions):
        return False
    if any(not 0 <= int(wire) < len(mapping) for wire in instructions[index].wires):
        return False
    from flagquantum.simulation.statevector.adjoint import _is_diagonal_instruction

    from ...program_cache import remap_instruction_qubits
    from ..planning.policy import literal_control_pair

    instruction = remap_instruction_qubits(instructions[index], mapping)
    if not literal_control_pair(instruction) or _is_diagonal_instruction(instruction):
        return False
    control, target = (int(wire) for wire in instruction.wires)
    if control not in sharded or target in sharded:
        return False
    rank_shift = len(sharded) - sharded.index(control) - 1
    owns_control_zero: bool = ((rank >> rank_shift) & 1) == 0
    return owns_control_zero


def _cz_axes(sweep: _ShardedForwardSweep, gate: Instruction) -> tuple[int, ...] | None:
    """Select the local 11 sector. A fixed zero bit makes this rank inactive."""
    n = sweep.ir.n_wires
    local = n - len(sweep.plan.sharded_qubits)
    axes = []
    for logical in gate.wires:
        wire = sweep.persistent_mapping[logical]
        if wire < local:
            axes.append(wire)
        elif not (sweep.rank >> (n - 1 - wire)) & 1:
            return None
    return tuple(sorted(axes, reverse=True))


def _apply_cz(state: torch.Tensor, axes: tuple[int, ...] | None) -> None:
    if axes is None:
        return
    # Select higher dimensions first so lower dimension numbers stay valid.
    sector = state.view((state.shape[0],) + (2,) * (state.shape[1].bit_length() - 1))
    for axis in axes:
        sector = sector.select(axis + 1, 1)
    sector.neg_()


def _record(sweep: _ShardedForwardSweep, plan: Replay) -> None:
    """Admit only complete local steps. Partial AOT hits run normally."""
    from flagquantum.simulation.statevector.triton.sharding import (
        Batch,
        recording,
    )

    plan.complete = True
    _initialize_prefix(sweep, plan.initial_sectors)
    evidence = sweep.kernel_dispatch_evidence.decisions
    while sweep.index < len(sweep.ir.instructions):
        start = sweep.index
        boundary = start in sweep.swaps_before
        if boundary:
            if not sweep.swaps_before[start] or (
                sweep.layout_slots is None
                and sweep.world_size == 2
                # A projection has no collective slots but must be replayed.
                and not (
                    sweep.local_projection is not None
                    and start == sweep.local_projection.stop
                )
            ):
                sweep.index = sweep.step(start)
                continue
            fused = sweep._apply_swaps(start)
            if sweep.last_exchange is not None:
                plan.exchanges[start] = sweep.last_exchange
            if fused:
                sweep.local_count += fused
                sweep.index += fused
                continue
            if sweep.last_exchange is None:
                sweep.index = sweep.after_swap(start)
                continue
        diagonal = getattr(sweep, "local_diagonal_count", 0)
        local = sweep.local_count
        communication_before = getattr(sweep, "communication_count", 0)
        before = evidence.copy()
        # The literal program key already excludes mutable parameters,
        # custom matrices and gate metadata. Exclude NaN and overflow too.
        zero_start = start == 0 and all(
            abs(v) <= 3.4e38
            for g in sweep.ir.instructions[:512]
            for v in g.params.values()
        )
        batch = Batch(zero_start=zero_start)
        token = recording.set(batch)
        try:
            sweep.index = sweep.after_swap(start) if boundary else sweep.step(start)
        finally:
            recording.reset(token)
        local_delta = sweep.local_count - local
        index_delta = sweep.index - start
        delta = tuple(
            (d, n - before.get(d, 0))
            for d, n in evidence.items()
            if n != before.get(d, 0)
        )
        single_local = (
            not batch.commands
            and batch.valid
            and not batch.out_of_place
            and getattr(sweep, "communication_count", 0) == communication_before
            and local_delta == index_delta == 1
            and not delta
        )
        if single_local and getattr(sweep, "local_diagonal_count", 0) == diagonal + 1:
            gate = sweep.ir.instructions[start]
            if (
                gate.name == "cz"
                and gate.matrix is None
                and not gate.params
                and not gate.metadata
                and sweep.local_output_in_place
                and sweep.plan.distribution == "qubit_address_sharded"
            ):
                plan.cz[start] = _cz_axes(sweep, gate)
                continue
        sharded_control_noop = single_local and _is_sharded_control_noop(sweep, start)
        if (not batch.commands and not sharded_control_noop) or (
            not batch.valid or local_delta != index_delta
        ):
            plan.incomplete.append(
                (
                    start,
                    ("boundary" if boundary else "step")
                    + f":commands={len(batch.commands)},valid={batch.valid},"
                    f"out_of_place={batch.out_of_place},"
                    f"local_delta={local_delta},"
                    f"index_delta={index_delta},"
                    f"sharded_control_noop={sharded_control_noop}",
                )
            )
            plan.complete = False
            continue
        if sum(n for _, n in delta) == len(batch.commands) and all(
            d.accelerated for d, _ in delta
        ):
            target = plan.tails if boundary else plan.steps
            target[start] = Step(sweep.index, batch, delta)
        else:
            plan.incomplete.append(
                (
                    start,
                    ("boundary" if boundary else "step") + f":evidence_mismatch,"
                    f"commands={len(batch.commands)},"
                    f"delta={delta},local_delta={sweep.local_count - local},"
                    f"index_delta={sweep.index - start}",
                )
            )
            plan.complete = False


def _execute(
    sweep: _ShardedForwardSweep,
    plan: Replay,
    stream: int,
    regions: Regions | None = None,
) -> None:
    from ..communication.hierarchical import HierarchicalExchange
    from ..communication.joint import JointExchange

    _initialize_prefix(sweep, plan.initial_sectors)
    previous: tuple[Batch, int] | None = None
    while sweep.index < len(sweep.ir.instructions):
        if (
            regions is not None
            and (region := regions.spans.get(sweep.index)) is not None
        ):
            from .regions import launch

            if launch(sweep, region):
                continue
        exchange = plan.exchanges.get(sweep.index)
        step = (plan.tails if exchange else plan.steps).get(sweep.index)
        if isinstance(exchange, JointExchange) and exchange.split is not None:
            # The receive consumed the first three gates at this boundary.
            tail = plan.steps.get(sweep.index + exchange.consumed)
            if tail is not None and not tail.batch.out_of_place:
                step = tail
        pipelined = bool(
            isinstance(exchange, (JointExchange, HierarchicalExchange))
            and exchange.first_half is not None
            and step is not None
            and step.batch.half_prefix > 0
        )
        state = sweep.shard_state.amplitudes
        if (
            pipelined
            and step is not None
            and step.batch.out_of_place
            and sweep.cx_segment_scratch is None
        ):
            try:
                sweep.cx_segment_scratch = torch.empty_like(state)
            except torch.OutOfMemoryError:
                # The next exchange has not started. Complete both halves
                # of the preceding step before reverting to eager execution.
                if previous is not None:
                    producer, count = previous
                    producer.finish_suffix(state.chunk(2, dim=1)[1], stream, count)
                sweep.auto_cx_segment = False
                while sweep.index < len(sweep.ir.instructions):
                    sweep.index = sweep.step(sweep.index)
                return
        if previous is not None:
            assert isinstance(exchange, JointExchange)
            consumer = step.batch if pipelined and step is not None else None
            consumed = exchange.submit(
                sweep, batch=consumer, stream=stream, previous=previous
            )
            previous = None
            if consumed and not pipelined:
                sweep.index += exchange.consumed
                sweep.local_count += exchange.consumed
                continue
        elif pipelined:
            assert (
                isinstance(exchange, (JointExchange, HierarchicalExchange))
                and step is not None
            )
            exchange.submit(sweep, batch=step.batch, stream=stream)
        elif exchange is not None and exchange.submit(sweep):
            count = exchange.consumed
            sweep.index += count
            sweep.local_count += count
            continue
        # A packed exchange can transfer ownership to the staging buffer.
        # Both the next batch and any scratch rotation must use its output.
        state = sweep.shard_state.amplitudes
        if sweep.index in plan.cz:
            _apply_cz(state, plan.cz[sweep.index])
            sweep.local_count += 1
            sweep.local_diagonal_count += 1
            sweep.index += 1
            continue
        if step is None:
            sweep.index = (
                sweep.after_swap(sweep.index) if exchange else sweep.step(sweep.index)
            )
            continue
        if step.batch.out_of_place and sweep.cx_segment_scratch is None:
            try:
                sweep.cx_segment_scratch = torch.empty_like(state)
            except torch.OutOfMemoryError:
                # A different segmentation can change all subsequent cursors.
                sweep.auto_cx_segment = False
                if exchange is not None:
                    sweep.index = sweep.after_swap(sweep.index)
                while sweep.index < len(sweep.ir.instructions):
                    sweep.index = sweep.step(sweep.index)
                return
        # Only the single-host two-wave triple has a measured overlap window.
        # An already submitted prefix cannot also become a deferred suffix.
        defer = 0
        if (
            regions is None
            and not step.batch.out_of_place
            and state.is_cuda
            and state.dtype == torch.complex64
            and state.numel() == 1 << 29
            and sweep.local_world_size == sweep.world_size == 8
            and isinstance(upcoming := plan.exchanges.get(step.stop), JointExchange)
            and upcoming.parts == 14
            and upcoming.first_half == 0
            and not upcoming.direct
        ):
            start = step.batch.half_prefix if pipelined else 0
            defer = min(4, step.batch.half_suffix, len(step.batch.commands) - start)
        if defer:
            step.batch.submit(state, None, stream, skip_prefix=pipelined, defer=defer)
            previous = step.batch, defer
        elif pipelined:
            step.batch.submit(state, sweep.cx_segment_scratch, stream, skip_prefix=True)
        else:
            step.batch.submit(state, sweep.cx_segment_scratch, stream)
        if step.batch.out_of_place:
            assert sweep.cx_segment_scratch is not None
            sweep.shard_state = replace(
                sweep.shard_state, amplitudes=sweep.cx_segment_scratch
            )
            sweep.cx_segment_scratch = state
        for decision, count in step.evidence:
            sweep.kernel_dispatch_evidence.record(decision, count=count)
        sweep.peak_scratch = max(
            sweep.peak_scratch, state.numel() * state.element_size()
        )
        sweep.local_count += step.stop - sweep.index
        sweep.index = step.stop
