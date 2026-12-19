"""Local and scoped distributed graph replay for warmed literal shard programs."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from flagquantum.compute.local.pytorch import capture_cuda_graph, cuda_current_stream

from ...forward import _ket_checkpoint_mode

if TYPE_CHECKING:
    from flagquantum.compute.local.pytorch import CUDAGraphReplay

    from ...forward_sweep import _ShardedForwardSweep
    from ...kernel_dispatch import KernelDecision
    from .regions import Regions
    from .replay import Replay


@dataclass
class ShardGraph:
    runner: CUDAGraphReplay
    group: dist.ProcessGroup
    buffers: tuple[torch.Tensor, ...]
    slots: torch.Tensor | None
    mapping: tuple[int, ...]
    evidence: dict[KernelDecision, int]
    messages: int
    sent: int
    scratch: int
    prefetch: int
    pipelined: int
    transport: tuple[torch.Tensor, torch.Tensor] | None
    operands: tuple[torch.Tensor, ...]


@dataclass
class _Scope:
    owner: Replay | None = None

    votes: torch.Tensor | None = None
    stream: object | None = None
    reuse_output: bool = False

    def agree(self, action: int, device: torch.device, group: dist.ProcessGroup) -> int:
        # Do not upload a pageable CPU tensor on every replay. Keep the
        # three immutable proposals and the reduction target on one stream.
        stream = cuda_current_stream(device)
        if self.votes is None or self.stream != stream:
            self.votes = torch.tensor(
                [[0, 0], [1, -1], [2, -2], [0, 0]], dtype=torch.int32, device=device
            )
            self.stream = stream
        vote = self.votes[3]
        vote.copy_(self.votes[action])
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
        choice, negative_max = vote.tolist()
        return choice if choice == -negative_max else 0

    def release(self) -> None:
        owner, self.owner = self.owner, None
        if owner is not None and owner.graph is not None:
            graph, owner.graph = owner.graph, None
            # Explicitly destroy the executable even if diagnostics retain
            # a Python reference to the old graph after group teardown.
            graph.runner.stream.synchronize()
            graph.runner.graph.reset()


_scope: ContextVar[_Scope | None] = ContextVar("distributed_graph_replay", default=None)


@contextmanager
def distributed_graph_replay(*, reuse_output: bool = False) -> Iterator[None]:
    """Scope one serial caller per worker, before NCCL group teardown.

    With reuse_output the shard is read-only and borrowed until the next
    invocation. Finish consumers on the caller stream or clone before reuse.
    """
    active = _scope.get()
    if active is not None:
        if active.reuse_output != reuse_output:
            raise ValueError("nested graph scopes must agree on output ownership")
        yield
        return
    scope = _Scope(reuse_output=reuse_output)
    token = _scope.set(scope)
    try:
        yield
    finally:
        _scope.reset(token)
        scope.release()


def prepare_storage(sweep: _ShardedForwardSweep, *, fresh: bool = False) -> None:
    """Borrow only private graph buffers. Rebuild caller-visible indices."""
    from ...local_execution import (
        _wrap_shard,
        initialize_statevector_shard,
        use_compact_global_indices,
    )
    from .replay import exchange_buffers

    compact = use_compact_global_indices(
        sweep.plan,
        sweep.rank,
        local_amplitude_threshold=sweep.compact_index_threshold,
    )
    scope = _scope.get()
    plan = sweep.layers.replay
    if scope is not None and scope.owner is not plan:
        scope.release()
    graph: ShardGraph | Regions | None = None
    if not fresh and sweep.auto_layout and plan is not None and plan.rank == sweep.rank:
        if scope is not None and scope.owner is plan:
            graph = plan.graph
        elif scope is None:
            graph = plan.regions
    sweep.borrowed_graph = graph is not None
    if graph is None:
        sweep.shard_state = initialize_statevector_shard(
            sweep.plan,
            rank=sweep.rank,
            device=sweep.resolved_device,
            dtype=sweep.dtype,
            compact_global_indices=compact,
        )
    else:
        sweep.shard_state = _wrap_shard(
            sweep.plan, sweep.rank, graph.buffers[0], compact
        )
    sweep.layout_send_buffer = sweep.layout_receive_buffer = sweep.layout_slots = None
    if isinstance(graph, ShardGraph) and graph.transport is not None:
        sweep.layout_send_buffer, sweep.layout_receive_buffer = graph.transport
    elif sweep.persistent_plan is not None and sweep.persistent_plan.swaps:
        sweep.layout_send_buffer, sweep.layout_receive_buffer, sweep.layout_slots = (
            exchange_buffers(sweep, graph.slots if graph else None)
        )


def try_graph(sweep: _ShardedForwardSweep, plan: Replay | None) -> bool:
    """Agree on one action before issuing any captured NCCL operations."""
    scope = _scope.get()
    if scope is None:
        from .regions import try_regions

        return try_regions(sweep, plan)
    group = sweep.process_group if sweep.process_group is not None else dist.group.WORLD
    if group is None:
        scope.release()
        return False
    if scope.owner is not plan or (
        plan is not None and plan.graph is not None and plan.graph.group is not group
    ):
        scope.release()
    state = sweep.shard_state.amplitudes
    eligible = (
        plan is not None
        and plan.complete
        and bool(plan.steps)
        and (
            not sweep.swaps_before
            or sweep.layout_slots is not None
            or (
                sweep.world_size in (4, 8)
                and sweep.layout_send_buffer is not None
                and sweep.layout_receive_buffer is not None
                and plan.exchanges.keys() == sweep.swaps_before.keys()
            )
        )
        and _ket_checkpoint_mode() != "all"
    )
    graph = plan.graph if eligible and plan is not None else None
    action = 2 if graph is not None and graph.group is group else int(eligible)
    if (
        action == 1
        and plan is not None
        and any(
            step.batch.out_of_place
            for step in (*plan.steps.values(), *plan.tails.values())
        )
        and sweep.cx_segment_scratch is None
    ):
        try:
            sweep.cx_segment_scratch = torch.empty_like(state)
        except torch.OutOfMemoryError:
            action = 0
    # A missed cache entry on either rank forces ordinary execution.
    # Neither rank may capture while its peer is replaying.
    choice = scope.agree(action, state.device, group)
    if not choice:
        scope.release()
        return False
    assert plan is not None
    if choice == 1:
        graph = _capture(sweep, plan, group)
        plan.graph = graph
        scope.owner = plan
    assert graph is not None
    if scope.reuse_output:
        # Exclusive to this scope. Fence the caller launch against capture
        # and keep release() ordered after the final use of graph storage.
        runner = graph.runner
        caller = cuda_current_stream(state.device)
        caller.wait_stream(runner.stream)
        try:
            runner.graph.replay()
        finally:
            runner.stream.wait_stream(caller)
        result = runner.output.detach()
    else:
        result = graph.runner.replay()
    sweep.shard_state = replace(sweep.shard_state, amplitudes=result)
    sweep.persistent_mapping = list(graph.mapping)
    sweep.kernel_dispatch_evidence.decisions = graph.evidence.copy()
    sweep.communication_count = graph.messages
    sweep.communication_bytes = graph.sent
    sweep.peak_scratch = graph.scratch
    if sweep.exchange_workspace is not None:
        sweep.exchange_workspace.pipeline_prefetch_count = graph.prefetch
        sweep.exchange_workspace.pipelined_gate_count = graph.pipelined
    sweep.index = sweep.local_count = len(sweep.ir.instructions)
    plan.graph_replays += 1
    return True


def _capture(
    sweep: _ShardedForwardSweep, plan: Replay, group: dist.ProcessGroup
) -> ShardGraph:
    from .replay import _execute

    state = sweep.shard_state.amplitudes
    buffers = tuple(
        t
        for t in (state, sweep.cx_segment_scratch, sweep.layout_slots)
        if t is not None
    )
    constants = tuple(
        t
        for step in (*plan.steps.values(), *plan.tails.values())
        for t in step.batch.constants
    )

    def execute() -> torch.Tensor:
        state.zero_()
        if sweep.rank == 0:
            state[:, 0].fill_(1)
        _execute(sweep, plan, cuda_current_stream(state.device).cuda_stream)
        return sweep.shard_state.amplitudes

    # NCCL and the transpose consumers retain the same pointers on
    # every replay. Keep both half-shard buffers and all matrix operands
    # alive until graph reset, including across a preparation-cache miss.
    transport = None
    if sweep.world_size > 2 and sweep.swaps_before:
        assert (
            sweep.layout_send_buffer is not None
            and sweep.layout_receive_buffer is not None
        )
        transport = (sweep.layout_send_buffer, sweep.layout_receive_buffer)
    operands = (*sweep.matrices, *constants)
    runner = capture_cuda_graph(
        state.device, (*buffers, *(transport or ()), *operands), execute, warmed=True
    )
    if runner is None:
        raise RuntimeError("shard graph attempted a pageable transfer during capture")
    return ShardGraph(
        runner,
        group,
        buffers,
        sweep.layout_slots,
        tuple(sweep.persistent_mapping),
        sweep.kernel_dispatch_evidence.decisions.copy(),
        sweep.communication_count,
        sweep.communication_bytes,
        sweep.peak_scratch,
        (
            sweep.exchange_workspace.pipeline_prefetch_count
            if sweep.exchange_workspace
            else 0
        ),
        (
            sweep.exchange_workspace.pipelined_gate_count
            if sweep.exchange_workspace
            else 0
        ),
        transport,
        operands,
    )
