"""Preparation for literal rotations and two-rank shard exchanges."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from flagquantum.simulation.gate_matrix import _PARAMETER_BATCH_WINDOW, gate_matrix
from flagquantum.simulation.statevector.operations import _instruction_matrix

from ...environment import get_bool
from .cache import recent

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.simulation.kernels.triton.statevector.sharding.batch import Batch

    from ...forward_sweep import _ShardedForwardSweep
    from ...kernel_dispatch import KernelDecision
    from ..communication.exchange import Exchange
    from ..communication.joint import JointExchange
    from .graph import ShardGraph
    from .regions import Regions


def exchange_buffers(
    sweep: _ShardedForwardSweep,
    slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    state = sweep.shard_state.amplitudes
    shape = (state.shape[0], state.shape[1] // 2)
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
    return state.new_empty(shape), state.new_empty(shape), None


def literal_matrices(
    instructions: tuple[Instruction, ...], device: torch.device
) -> tuple[torch.Tensor, ...]:
    """Build each family of scalar rotations with one batched operator call."""
    if _PARAMETER_BATCH_WINDOW.get() is not None:
        return ()
    groups: dict[tuple[str, str], list[int]] = {}
    for i, gate in enumerate(instructions):
        if (
            gate.name in {"rx", "ry", "rz"}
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
            dtype=torch.float32,
            device=device,
        )
        entry = replace(instructions[indices[0]], params={key: angles})
        batch = gate_matrix(
            entry, bsz=len(indices), device=device, dtype=torch.complex64
        )
        matrices.update(zip(indices, batch.contiguous().unbind(), strict=True))
    if not matrices:
        return ()
    # The same fixed CX matrix is read by every factor, independent of
    # physical operands. Keep custom matrices and metadata on the normal path.
    cx = None
    for i, g in enumerate(instructions):
        if i in matrices:
            continue
        fixed = (
            g.name == "cx"
            and len(g.wires) == 2
            and not g.params
            and not g.metadata
            and g.matrix is None
        )
        if fixed and cx is not None:
            matrices[i] = cx
        else:
            matrices[i] = _instruction_matrix(g, device=device, dtype=torch.complex64)
            if fixed:
                cx = matrices[i]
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
    exchanges: dict[int, Exchange | JointExchange] = field(default_factory=dict)
    tails: dict[int, Step] = field(default_factory=dict)
    graph: ShardGraph | None = None
    rank: int = 0
    skip_regions: bool = False
    regions: Regions | None = None
    graph_replays: int = 0
    complete: bool = False


def reuse_segment(sweep: _ShardedForwardSweep, length: int) -> bool:
    """A short CX network may reuse a buffer and a generic precompiled kernel."""
    if length < 2 or not sweep.auto_layout or sweep.cx_segment_scratch is None:
        return False
    from flagquantum.simulation.kernels.triton.statevector.sharding.aot import function

    return (
        function(
            sweep.cx_segment_scratch.device, "shard-network", sweep.shard_functions
        )
        is not None
    )


def run_steps(sweep: _ShardedForwardSweep) -> None:
    if sweep.auto_layout:
        key = _key(sweep)
        plan = sweep.layers.replay
        if plan is not None and plan.key != key:
            plan = None
        from .graph import prepare_storage, try_graph

        if try_graph(sweep, plan):
            return
        if sweep.borrowed_graph:
            # A changed key, group or a missed vote invalidates borrowed storage.
            prepare_storage(sweep, fresh=True)
        if key is not None:
            if plan is None:
                plan = Replay(key, rank=sweep.rank)
                _record(sweep, plan)
                plan.complete = (
                    plan.complete
                    and sweep.local_count == len(sweep.ir.instructions)
                    and sweep.local_diagonal_count == 0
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
                from flagquantum.simulation.kernels.triton.statevector import (
                    runtime_tile_aot as aot,
                )

                device = sweep.shard_state.amplitudes.device
                with aot._active_context(device, initialize=False):
                    _execute(sweep, plan, cuda_current_stream(device).cuda_stream)
            return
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
    from flagquantum.simulation.kernels.triton.statevector import (
        runtime_tile_aot as aot,
    )
    from flagquantum.simulation.kernels.triton.statevector.aot import validation
    from flagquantum.simulation.kernels.triton.statevector.sharding import (
        aot as shard_aot,
    )

    from ..communication.topology import joint_mode

    device = sweep.shard_state.amplitudes.device
    if not shard_aot._enabled() or aot._jit_requested():
        return None
    arch = aot._device_arch(device)
    directory = validation._artifact_directory(os.getenv("FQ_TRITON_AOT_DIRECTORY"))
    if arch is None or not validation._artifact_present(
        directory, validation._artifact_name("shard-single", arch)
    ):
        return None
    if not (aot._can_skip_triton_import() or aot._triton_allows_aot()):
        return None
    context = aot.matrix_context(device)
    if context is None:
        return None
    return (
        directory,
        context,
        cuda_current_stream(device),
        sweep.rank,
        sweep.partition_width,
        sweep.layer_options,
        sweep._local_1q,
        sweep._local_cx,
        sweep.cx_segment_decision,
        sweep.auto_cx_segment,
        sweep.exchange_buffer_bytes,
        sweep.layout_slots is not None,
        get_bool("FQ_STATEVECTOR_SHARD_PIPELINE", False),
        joint_mode(),
        get_bool("FQ_STATEVECTOR_JOINT_PIPELINE", True),
        get_bool("FQ_STATEVECTOR_SECTOR_COPY", True),
        sweep.process_group if sweep.process_group is not None else dist.group.WORLD,
        get_bool("FQ_STATEVECTOR_TRITON_TRANSPOSE_1Q", True),
        os.getenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS"),
    )


def _record(sweep: _ShardedForwardSweep, plan: Replay) -> None:
    """Admit only complete local steps. Partial AOT hits run normally."""
    from flagquantum.simulation.kernels.triton.statevector.sharding.batch import (
        Batch,
        recording,
    )

    plan.complete = True
    evidence = sweep.kernel_dispatch_evidence.decisions
    while sweep.index < len(sweep.ir.instructions):
        start = sweep.index
        boundary = start in sweep.swaps_before
        if boundary:
            if not sweep.swaps_before[start] or (
                sweep.layout_slots is None and sweep.world_size == 2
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
        local = sweep.local_count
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
        if (
            not batch.commands
            or not batch.valid
            or sweep.local_count - local != sweep.index - start
        ):
            plan.complete = False
            continue
        delta = tuple(
            (d, n - before.get(d, 0))
            for d, n in evidence.items()
            if n != before.get(d, 0)
        )
        if sum(n for _, n in delta) == len(batch.commands) and all(
            d.accelerated for d, _ in delta
        ):
            target = plan.tails if boundary else plan.steps
            target[start] = Step(sweep.index, batch, delta)
        else:
            plan.complete = False


def _execute(
    sweep: _ShardedForwardSweep,
    plan: Replay,
    stream: int,
    regions: Regions | None = None,
) -> None:
    from ..communication.joint import JointExchange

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
        pipelined = False
        if (
            isinstance(exchange, JointExchange)
            and exchange.first_half is not None
            and step is not None
            and step.batch.half_prefix > 0
        ):
            pipelined = True
            exchange.submit(sweep, batch=step.batch, stream=stream)
        elif exchange is not None and exchange.submit(sweep):
            count = exchange.consumed
            sweep.index += count
            sweep.local_count += count
            continue
        if step is None:
            sweep.index = (
                sweep.after_swap(sweep.index) if exchange else sweep.step(sweep.index)
            )
            continue
        state = sweep.shard_state.amplitudes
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
        if pipelined:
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
