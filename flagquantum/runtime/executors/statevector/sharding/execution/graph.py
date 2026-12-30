"""Local and scoped distributed graph replay for warmed literal shard programs."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from flagquantum.compute.local.pytorch import (
    capture_cuda_graph,
    cuda_current_stream,
    cuda_free_bytes,
    cuda_stream_is_capturing,
)
from flagquantum.runtime.distributed.scope_state import (
    _resolve_process_group,
    has_active_distributed_context,
)

from ...environment import get_bool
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
    intra_messages: int
    intra_bytes: int
    inter_messages: int
    inter_bytes: int
    transport: tuple[torch.Tensor, torch.Tensor] | None
    operands: tuple[torch.Tensor, ...]
    hierarchical_transport: tuple[torch.Tensor, torch.Tensor] | None = None
    hierarchical_quant_buffers: tuple[torch.Tensor, ...] | None = None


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


def _projection_only(sweep: _ShardedForwardSweep) -> bool:
    """Later swaps still require transport buffers and graph eligibility checks."""
    projection = getattr(sweep, "local_projection", None)
    return projection is not None and projection.only_boundary


def wide_layout_fits(device: torch.device, group: dist.ProcessGroup | None) -> bool:
    """Agree on scratch capacity before any rank commits to a wide layout."""
    if cuda_stream_is_capturing(device):
        return False
    # A 30-bit complex64 shard takes 8 GiB. Two half-shard exchanges
    # need another 8 GiB. Leave 4 GiB for workspace and NCCL startup.
    try:
        ready = cuda_free_bytes(device) >= 20 << 30
    except RuntimeError:
        ready = False
    vote = torch.tensor(int(ready), device=device, dtype=torch.int32)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    return bool(vote.item())


def _reserve_joint_halves(
    state: torch.Tensor, group: dist.ProcessGroup | None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Use two half-shard buffers only if every worker can hold both."""
    # Allocate the vote before trying optional storage. A failed allocation
    # must still participate in the same collective as successful peers.
    vote = torch.zeros((), device=state.device, dtype=torch.int32)
    buffers = None
    try:
        # Keep another shard free for scratch, NCCL and allocator overhead.
        enough = cuda_free_bytes(state.device) >= 2 * state.nbytes
    except RuntimeError:
        enough = False
    if enough:
        shape = (1, state.numel() // 2)
        try:
            buffers = (state.new_empty(shape), state.new_empty(shape))
        except torch.OutOfMemoryError:
            buffers = None
        if buffers is not None:
            vote.fill_(1)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    return buffers if vote.item() else None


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
        if plan is not None and scope is not None and scope.owner is plan:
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
    # Vote once per sweep, including replay cache hits. A fresh restart
    # can be rank-local and must reuse the original transport decision.
    state = sweep.shard_state.amplitudes
    if (
        not fresh
        and scope is None
        # Preserve existing compact plans without allocating or voting.
        and sweep.pipeline_axis_changed
        and sweep.auto_layout
        and sweep.forward_only
        and sweep.world_size == 8
        and sweep.local_world_size == 4
        and state.is_cuda
        and state.shape == (1, 1 << 29)
        and state.dtype == torch.complex64
        and sweep.swaps_before
        and get_bool("FQ_STATEVECTOR_SECTOR_COPY", True)
        and not cuda_stream_is_capturing(state.device)
    ):
        from ..communication.joint import compact_joint_buffers

        if compact_joint_buffers(sweep):
            sweep.joint_reservation = _reserve_joint_halves(state, sweep.process_group)
    sweep.layout_send_buffer = sweep.layout_receive_buffer = sweep.layout_slots = None
    sweep.hierarchical_send_buffer = sweep.hierarchical_receive_buffer = None
    sweep.hierarchical_quant_buffers = None
    hierarchical_storage = graph is None and _needs_hierarchical_storage(sweep)
    if isinstance(graph, ShardGraph) and graph.transport is not None:
        sweep.layout_send_buffer, sweep.layout_receive_buffer = graph.transport
    elif hierarchical_storage:
        from ..communication.hierarchical import (
            allocate_hierarchical_quant_buffers,
            allocate_hierarchical_transport,
            hierarchical_cross_dtype,
            hierarchical_dynamic_int8,
        )

        state = sweep.shard_state.amplitudes
        (
            sweep.layout_send_buffer,
            sweep.layout_receive_buffer,
            sweep.hierarchical_send_buffer,
            sweep.hierarchical_receive_buffer,
        ) = allocate_hierarchical_transport(state, hierarchical_cross_dtype(sweep))
        if hierarchical_dynamic_int8(sweep):
            from ..communication.hierarchical import (
                configured_dynamic_int8_block_size,
            )

            sweep.hierarchical_quant_buffers = allocate_hierarchical_quant_buffers(
                state,
                configured_dynamic_int8_block_size(),
                full=get_bool("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", False),
            )
    elif (
        sweep.persistent_plan is not None
        and sweep.persistent_plan.swaps
        and not _projection_only(sweep)
    ):
        sweep.layout_send_buffer, sweep.layout_receive_buffer, sweep.layout_slots = (
            exchange_buffers(sweep, graph.slots if graph else None)
        )
    if isinstance(graph, ShardGraph):
        if graph.hierarchical_transport is not None:
            (
                sweep.hierarchical_send_buffer,
                sweep.hierarchical_receive_buffer,
            ) = graph.hierarchical_transport
        if graph.hierarchical_quant_buffers is not None:
            sweep.hierarchical_quant_buffers = graph.hierarchical_quant_buffers


def _needs_hierarchical_storage(sweep: _ShardedForwardSweep) -> bool:
    """Allocate persistent full-shard buffers only for a bindable 2x8 path."""
    if (
        not get_bool("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", True)
        or has_active_distributed_context()
        or (sweep.world_size, sweep.local_world_size) != (16, 8)
        or sweep.process_group is not None
        or sweep.backend != "nccl"
        or not getattr(sweep, "local_output_in_place", False)
        or getattr(sweep, "persistent_plan", None) is None
        or _ket_checkpoint_mode() == "all"
    ):
        return False
    state = sweep.shard_state.amplitudes
    rank_bits = sweep.plan.rank_address_bits
    n_qubits = sweep.ir.n_wires
    local_bits = n_qubits - rank_bits
    if (
        state.ndim != 2
        or state.shape[0] != 1
        or not state.is_contiguous()
        or not state.is_cuda
        or state.dtype not in (torch.complex64, torch.complex128)
        or rank_bits != 4
        or local_bits < 4
        or state.shape[1] != 1 << local_bits
    ):
        return False
    for boundary in sweep.swaps_before.values():
        if len(boundary) != 4:
            continue
        if len({swap.local_physical_qubit for swap in boundary}) != 4:
            continue
        if any(
            not 0 <= swap.local_physical_qubit < local_bits
            or not local_bits <= swap.sharded_physical_qubit < n_qubits
            for swap in boundary
        ):
            continue
        bits = {n_qubits - 1 - swap.sharded_physical_qubit for swap in boundary}
        if bits == {0, 1, 2, 3}:
            return True
    return False


def try_graph(sweep: _ShardedForwardSweep, plan: Replay | None) -> bool:
    """Agree on one action before issuing any captured NCCL operations."""
    scope = _scope.get()
    if scope is None:
        from .regions import try_regions

        return try_regions(sweep, plan)
    group = _resolve_process_group(sweep.process_group)
    if group is None and has_active_distributed_context():
        scope.release()
        return False
    if group is None:
        group = dist.group.WORLD
    if group is None:
        scope.release()
        return False
    if scope.owner is not plan or (
        plan is not None and plan.graph is not None and plan.graph.group is not group
    ):
        scope.release()
    state = sweep.shard_state.amplitudes
    hierarchical = plan is not None and any(
        exchange.__class__.__name__ == "HierarchicalExchange"
        for exchange in plan.exchanges.values()
    )
    needs_node_groups = plan is not None and any(
        exchange.__class__.__name__ == "HierarchicalExchange"
        and not getattr(exchange, "direct", False)
        for exchange in plan.exchanges.values()
    )
    if hierarchical and plan is not None:
        from ..communication.hierarchical import hierarchical_transport_valid
    eligible = (
        plan is not None
        and plan.complete
        and plan.graph_eligible
        and bool(plan.steps)
        and (
            not sweep.swaps_before
            or _projection_only(sweep)
            or sweep.layout_slots is not None
            or (
                sweep.world_size in (4, 8, 16)
                and sweep.layout_send_buffer is not None
                and sweep.layout_receive_buffer is not None
                and plan.exchanges.keys() == sweep.swaps_before.keys()
            )
        )
        and (not hierarchical or (hierarchical_transport_valid(sweep, state)))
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
        if (
            needs_node_groups
            and (sweep.world_size, sweep.local_world_size) == (16, 8)
            and sweep.process_group is None
        ):
            from ..communication.hierarchical import prepare_node_groups

            prepare_node_groups()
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
        workspace = sweep.exchange_workspace
        workspace.pipeline_prefetch_count = graph.prefetch
        workspace.pipelined_gate_count = graph.pipelined
        workspace.intra_node_message_count = graph.intra_messages
        workspace.intra_node_bytes = graph.intra_bytes
        workspace.inter_node_message_count = graph.inter_messages
        workspace.inter_node_bytes = graph.inter_bytes
    sweep.index = sweep.local_count = len(sweep.ir.instructions)
    sweep.local_diagonal_count = len(plan.cz)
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
    if sweep.world_size > 2 and sweep.swaps_before and not _projection_only(sweep):
        assert (
            sweep.layout_send_buffer is not None
            and sweep.layout_receive_buffer is not None
        )
        transport = (sweep.layout_send_buffer, sweep.layout_receive_buffer)
    hierarchical_transport = None
    if (
        sweep.hierarchical_send_buffer is not None
        or sweep.hierarchical_receive_buffer is not None
    ):
        assert (
            sweep.hierarchical_send_buffer is not None
            and sweep.hierarchical_receive_buffer is not None
        )
        hierarchical_transport = (
            sweep.hierarchical_send_buffer,
            sweep.hierarchical_receive_buffer,
        )
    hierarchical_quant_buffers = getattr(sweep, "hierarchical_quant_buffers", None)
    if hierarchical_quant_buffers is not None:
        hierarchical_quant_buffers = tuple(hierarchical_quant_buffers)
    operands = (*sweep.matrices, *constants)
    runner = capture_cuda_graph(
        state.device,
        (
            *buffers,
            *(transport or ()),
            *(hierarchical_transport or ()),
            *(hierarchical_quant_buffers or ()),
            *operands,
        ),
        execute,
        warmed=True,
    )
    if runner is None:
        raise RuntimeError("shard graph attempted a pageable transfer during capture")
    workspace = sweep.exchange_workspace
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
        (workspace.pipeline_prefetch_count if workspace is not None else 0),
        (workspace.pipelined_gate_count if workspace is not None else 0),
        workspace.intra_node_message_count if workspace is not None else 0,
        workspace.intra_node_bytes if workspace is not None else 0,
        workspace.inter_node_message_count if workspace is not None else 0,
        workspace.inter_node_bytes if workspace is not None else 0,
        transport,
        operands,
        hierarchical_transport,
        hierarchical_quant_buffers,
    )
