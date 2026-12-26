"""Collect communication and execution statistics from a completed forward sweep."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.distributed as dist

from ...distributed.identity import build_distributed_identity
from .forward import TorchDistributedStatevectorResult

if TYPE_CHECKING:
    from .forward_sweep import _ShardedForwardSweep


class _ResultTemplate:
    """Immutable fields reused by one warmed product-replay cache."""

    __slots__ = (
        "plan",
        "backend",
        "device",
        "rank",
        "world_size",
        "initialized",
        "qubit_layout",
        "cross_shard_fusion",
        "exchange_pipeline",
        "fields",
    )

    def __init__(
        self,
        plan: object,
        backend: str,
        device: str,
        rank: int,
        world_size: int,
        initialized: bool,
        qubit_layout: str,
        cross_shard_fusion: bool,
        exchange_pipeline: bool,
        fields: dict[str, object],
    ) -> None:
        self.plan = plan
        self.backend = backend
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.initialized = initialized
        self.qubit_layout = qubit_layout
        self.cross_shard_fusion = cross_shard_fusion
        self.exchange_pipeline = exchange_pipeline
        self.fields = fields


def sweep_result(self: _ShardedForwardSweep) -> TorchDistributedStatevectorResult:
    """Build the execution result from the swept state."""

    if self.persistent_plan is not None:
        self.logical_to_physical = tuple(
            self.persistent_mapping[self.logical_to_physical[wire]]
            for wire in range(self.ir.n_wires)
        )
        self.wire_layout = "persistent"
    initialized = dist.is_initialized()
    backend = str(self.backend)
    layers = getattr(self, "layers", None)
    warm_product = (
        layers is not None
        and getattr(layers, "cut_fast_accounting", None) is not None
        and self.product_plan is not None
        and self.full_cut
        and self.cut_graph
        and self.exchange_workspace is None
    )
    template = getattr(layers, "result_template", None) if warm_product else None
    if (
        template is not None
        and template.plan is self.plan
        and template.backend == backend
        and template.device == str(self.resolved_device)
        and template.rank == self.rank
        and template.world_size == self.world_size
        and template.initialized == initialized
        and template.qubit_layout == self.wire_layout
        and template.cross_shard_fusion == bool(self.fuse_cross_shard_gates)
        and template.exchange_pipeline == bool(self.pipeline_pair_exchange)
    ):
        result = object.__new__(TorchDistributedStatevectorResult)
        fields = result.__dict__
        fields.update(template.fields)
        fields["shard_state"] = self.shard_state
        fields["local_gate_count"] = self.local_count
        fields["peak_scratch_bytes"] = self.peak_scratch
        fields["logical_to_physical_qubits"] = self.logical_to_physical
        fields["kernel_dispatch_evidence"] = self.kernel_dispatch_evidence
        fields["persistent_inter_node_ket_checkpoints"] = tuple(
            self.persistent_inter_node_ket_checkpoints
        )
        return result

    result = TorchDistributedStatevectorResult(
        shard_state=self.shard_state,
        plan=self.plan,
        backend=backend,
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
            process_group_initialized=initialized,
        ),
        kernel_dispatch_evidence=self.kernel_dispatch_evidence,
        persistent_inter_node_ket_checkpoints=tuple(
            self.persistent_inter_node_ket_checkpoints
        ),
    )
    if layers is not None and warm_product:
        fields = result.__dict__.copy()
        # A replay cache must not retain an output shard or its evidence.
        fields["shard_state"] = None
        fields["kernel_dispatch_evidence"] = None
        fields["persistent_inter_node_ket_checkpoints"] = ()
        layers.result_template = _ResultTemplate(
            self.plan,
            backend,
            str(self.resolved_device),
            self.rank,
            self.world_size,
            initialized,
            self.wire_layout,
            bool(self.fuse_cross_shard_gates),
            bool(self.pipeline_pair_exchange),
            fields,
        )
    return result
