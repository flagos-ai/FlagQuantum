"""Opt-in two-rank graph replay for warmed literal shard programs."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from flagquantum.compute.local.pytorch import capture_cuda_graph, cuda_current_stream

from .forward import _ket_checkpoint_mode

if TYPE_CHECKING:
    from flagquantum.compute.local.pytorch import CUDAGraphReplay

    from .forward_sweep import _ShardedForwardSweep
    from .kernel_dispatch import KernelDecision
    from .shard_replay import Replay


@dataclass
class ShardGraph:
    runner: CUDAGraphReplay
    group: dist.ProcessGroup
    buffers: tuple[torch.Tensor, ...]
    mapping: tuple[int, ...]
    evidence: dict[KernelDecision, int]
    messages: int
    sent: int
    scratch: int


@dataclass
class _Scope:
    owner: Replay | None = None

    def release(self) -> None:
        if self.owner is not None and self.owner.graph is not None:
            self.owner.graph.runner.stream.synchronize()
            self.owner.graph = None
        self.owner = None


_scope: ContextVar[_Scope | None] = ContextVar("distributed_graph_replay", default=None)


@contextmanager
def distributed_graph_replay() -> Iterator[None]:
    """Use on both workers and exit before destroying the NCCL process group."""
    if _scope.get() is not None:
        yield
        return
    scope = _Scope()
    token = _scope.set(scope)
    try:
        yield
    finally:
        _scope.reset(token)
        scope.release()


def try_graph(sweep: _ShardedForwardSweep, plan: Replay | None) -> bool:
    """Agree on one action before issuing any captured NCCL operations."""
    scope = _scope.get()
    if scope is None:
        return False
    group = sweep.process_group if sweep.process_group is not None else dist.group.WORLD
    if scope.owner is not plan or (
        plan is not None and plan.graph is not None and plan.graph.group is not group
    ):
        scope.release()
    state = sweep.shard_state.amplitudes
    eligible = (
        plan is not None
        and plan.complete
        and bool(plan.steps)
        and (not sweep.swaps_before or sweep.layout_slots is not None)
        and _ket_checkpoint_mode() != "all"
    )
    graph = plan.graph if eligible else None
    action = 2 if graph is not None and graph.group is group else int(eligible)
    if (
        action == 1
        and plan is not None
        and any(step.batch.out_of_place for step in plan.steps.values())
        and sweep.cx_segment_scratch is None
    ):
        try:
            sweep.cx_segment_scratch = torch.empty_like(state)
        except torch.OutOfMemoryError:
            action = 0
    # A missed cache entry on either rank forces ordinary execution.
    # Neither rank may capture while its peer is replaying.
    vote = torch.tensor([action, -action], dtype=torch.int32, device=state.device)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    choice, negative_max = vote.tolist()
    if choice != -negative_max:
        scope.release()
        return False
    if not choice:
        return False
    assert plan is not None
    if choice == 1:
        graph = _capture(sweep, plan, group)
        plan.graph = graph
        scope.owner = plan
    assert graph is not None
    result = graph.runner.replay()
    sweep.shard_state = replace(sweep.shard_state, amplitudes=result)
    sweep.persistent_mapping = list(graph.mapping)
    sweep.kernel_dispatch_evidence.decisions = graph.evidence.copy()
    sweep.communication_count = graph.messages
    sweep.communication_bytes = graph.sent
    sweep.peak_scratch = graph.scratch
    sweep.index = sweep.local_count = len(sweep.ir.instructions)
    plan.graph_replays += 1
    return True


def _capture(
    sweep: _ShardedForwardSweep, plan: Replay, group: dist.ProcessGroup
) -> ShardGraph:
    from .shard_replay import _execute

    state = sweep.shard_state.amplitudes
    buffers = tuple(
        t
        for t in (state, sweep.cx_segment_scratch, sweep.layout_slots)
        if t is not None
    )
    constants = tuple(t for step in plan.steps.values() for t in step.batch.constants)

    def execute() -> torch.Tensor:
        state.zero_()
        if sweep.rank == 0:
            state[:, 0].fill_(1)
        _execute(sweep, plan, cuda_current_stream(state.device).cuda_stream)
        return sweep.shard_state.amplitudes

    runner = capture_cuda_graph(
        state.device, (*buffers, *sweep.matrices, *constants), execute, warmed=True
    )
    if runner is None:
        raise RuntimeError("shard graph attempted a pageable transfer during capture")
    return ShardGraph(
        runner,
        group,
        buffers,
        tuple(sweep.persistent_mapping),
        sweep.kernel_dispatch_evidence.decisions.copy(),
        sweep.communication_count,
        sweep.communication_bytes,
        sweep.peak_scratch,
    )
