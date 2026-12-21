"""Collect communication and execution statistics from a completed forward sweep."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.distributed as dist

from ...distributed.identity import build_distributed_identity
from .forward import TorchDistributedStatevectorResult

if TYPE_CHECKING:
    from .forward_sweep import _ShardedForwardSweep


def sweep_result(self: _ShardedForwardSweep) -> TorchDistributedStatevectorResult:
    """Build the execution result from the swept state."""

    if self.persistent_plan is not None:
        self.logical_to_physical = tuple(
            self.persistent_mapping[self.logical_to_physical[wire]]
            for wire in range(self.ir.n_wires)
        )
        self.wire_layout = "persistent"
    return TorchDistributedStatevectorResult(
        shard_state=self.shard_state,
        plan=self.plan,
        backend=str(self.backend),
        local_gate_count=self.local_count,
        distributed_gate_count=self.distributed_count,
        communication_count=self.communication_count,
        communication_bytes=self.communication_bytes,
        peak_scratch_bytes=self.peak_scratch,
        local_diagonal_gate_count=self.local_diagonal_count,
        executed_distributed_segment_count=self.executed_distributed_segments,
        fused_cross_shard_regions=self.fused_cross_shard_regions,
        fused_cross_shard_gate_count=self.fused_cross_shard_gate_count,
        cross_shard_fusion_enabled=bool(self.fuse_cross_shard_gates),
        exchange_workspace_allocation_count=(
            self.exchange_workspace.allocation_count
            if self.exchange_workspace is not None
            else 0
        ),
        exchange_workspace_reuse_count=(
            self.exchange_workspace.reuse_count
            if self.exchange_workspace is not None
            else 0
        ),
        exchange_workspace_reserved_bytes=(
            self.exchange_workspace.reserved_bytes
            if self.exchange_workspace is not None
            else 0
        ),
        exchange_pipeline_prefetch_count=(
            self.exchange_workspace.pipeline_prefetch_count
            if self.exchange_workspace is not None
            else 0
        ),
        exchange_pipelined_gate_count=(
            self.exchange_workspace.pipelined_gate_count
            if self.exchange_workspace is not None
            else 0
        ),
        exchange_pipeline_enabled=bool(self.pipeline_pair_exchange),
        exchange_subgroup_pipelined_gate_count=(
            self.exchange_workspace.subgroup_pipelined_gate_count
            if self.exchange_workspace is not None
            else 0
        ),
        intra_node_communication_count=(
            self.exchange_workspace.intra_node_message_count
            if self.exchange_workspace is not None
            else 0
        ),
        intra_node_communication_bytes=(
            self.exchange_workspace.intra_node_bytes
            if self.exchange_workspace is not None
            else 0
        ),
        inter_node_communication_count=(
            self.exchange_workspace.inter_node_message_count
            if self.exchange_workspace is not None
            else 0
        ),
        inter_node_communication_bytes=(
            self.exchange_workspace.inter_node_bytes
            if self.exchange_workspace is not None
            else 0
        ),
        qubit_layout=self.wire_layout,
        logical_to_physical_qubits=self.logical_to_physical,
        distributed_identity=build_distributed_identity(
            outer_backend=str(self.backend),
            logical_device=str(self.resolved_device),
            rank=self.rank,
            world_size=self.world_size,
            process_group_initialized=dist.is_initialized(),
        ),
        kernel_dispatch_evidence=self.kernel_dispatch_evidence,
        persistent_inter_node_ket_checkpoints=tuple(
            self.persistent_inter_node_ket_checkpoints
        ),
    )
