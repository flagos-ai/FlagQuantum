"""Shard exchange counters and distributed forward results."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from ...distributed.identity import DistributedIdentity
from .errors import FullStateMaterializationError
from .kernel_dispatch import KernelDispatchEvidence
from .measurement import _DistributedMeasurementMixin
from .models import DistributedStatevectorPlan, StatevectorShardState


@dataclass
class StatevectorExchangeWorkspace:
    """Reusable receive buffers for graph-free production forward execution.

    `local_world_size` and `rank` are the placement the plan resolved for the
    sweeping rank. Deriving them again from the environment here disagreed with
    the plan whenever the executor ran a subgroup `process_group`, because
    torchrun's `LOCAL_WORLD_SIZE` describes the default world only -- and these
    two counters are what a multi-node claim is read from.

    The defaults describe the narrowest placement a bare workspace can stand
    for: one rank on one host, so a peer at any other global rank counts as a
    network hop. Every executor passes its plan's placement explicitly.
    """

    local_world_size: int = 1
    rank: int = 0
    node_count: int | None = None
    buffers: dict[tuple[int, str, torch.dtype], torch.Tensor] = field(
        default_factory=dict
    )
    allocation_count: int = 0
    reuse_count: int = 0
    reserved_bytes: int = 0
    pipeline_prefetch_count: int = 0
    pipelined_gate_count: int = 0
    subgroup_pipelined_gate_count: int = 0
    intra_node_message_count: int = 0
    intra_node_bytes: int = 0
    inter_node_message_count: int = 0
    inter_node_bytes: int = 0
    direct_gloo: bool = False

    def record_peer_exchange(self, global_peer: int, byte_count: int) -> None:
        """Classify one rank's logical send bytes by the plan's node placement."""

        local_world_size = max(1, int(self.local_world_size))
        if self.node_count == 1 or (
            int(self.rank) // local_world_size == int(global_peer) // local_world_size
        ):
            self.intra_node_message_count += 1
            self.intra_node_bytes += int(byte_count)
        else:
            self.inter_node_message_count += 1
            self.inter_node_bytes += int(byte_count)

    def acquire(
        self, like: torch.Tensor, *, slot: int = 0, leading_factor: int = 1
    ) -> torch.Tensor:
        shape = (like.shape[0] * int(leading_factor), *like.shape[1:])
        required = math.prod(shape)
        key = (int(slot), str(like.device), like.dtype)
        buffer = self.buffers.get(key)
        if buffer is None or buffer.numel() < required:
            previous_bytes = (
                buffer.numel() * buffer.element_size() if buffer is not None else 0
            )
            buffer = torch.empty(required, dtype=like.dtype, device=like.device)
            self.buffers[key] = buffer
            self.allocation_count += 1
            self.reserved_bytes += (
                buffer.numel() * buffer.element_size() - previous_bytes
            )
        else:
            self.reuse_count += 1
        return buffer[:required].view(shape)


@dataclass(frozen=True)
class TorchDistributedStatevectorResult(_DistributedMeasurementMixin):
    """Rank-local result from the PyTorch-native numerical executor."""

    shard_state: StatevectorShardState
    plan: DistributedStatevectorPlan
    backend: str
    local_gate_count: int
    distributed_gate_count: int
    communication_count: int
    communication_bytes: int
    peak_scratch_bytes: int
    local_diagonal_gate_count: int
    executed_distributed_segment_count: int
    fused_cross_shard_regions: int
    fused_cross_shard_gate_count: int
    cross_shard_fusion_enabled: bool
    exchange_workspace_allocation_count: int
    exchange_workspace_reuse_count: int
    exchange_workspace_reserved_bytes: int
    exchange_pipeline_prefetch_count: int
    exchange_pipelined_gate_count: int
    exchange_pipeline_enabled: bool
    exchange_subgroup_pipelined_gate_count: int
    intra_node_communication_count: int
    intra_node_communication_bytes: int
    inter_node_communication_count: int
    inter_node_communication_bytes: int
    qubit_layout: str
    logical_to_physical_qubits: tuple[int, ...]
    distributed_identity: DistributedIdentity
    kernel_dispatch_evidence: KernelDispatchEvidence = field(
        default_factory=KernelDispatchEvidence
    )
    persistent_inter_node_ket_checkpoints: tuple[
        tuple[int, int, torch.Tensor], ...
    ] = ()

    def full_state(self) -> torch.Tensor:
        raise FullStateMaterializationError(
            "distributed statevector results are rank-local; full-state "
            "materialization is forbidden on the production executor"
        )

    def summary(self) -> dict[str, Any]:
        accelerator = self.backend in {"nccl", "flagos"}
        sharded = self.plan.world_size > 1
        return {
            "executor": "pytorch_native_distributed_statevector_v1",
            "backend": self.backend,
            "distributed_identity": self.distributed_identity.to_dict(),
            "claim_evidence_type": (
                "accelerator_semantics" if accelerator else "development_semantics"
            ),
            "distribution_semantics": (
                "sharded_across_ranks" if sharded else "single_device_fast_path"
            ),
            "world_size": self.plan.world_size,
            "local_world_size": self.plan.local_world_size,
            "node_count": self.plan.node_count,
            "rank": self.shard_state.rank,
            "wire_layout": self.qubit_layout,
            "logical_to_physical_wires": self.logical_to_physical_qubits,
            "amplitude_basis_order": (
                "canonical_logical"
                if self.logical_to_physical_qubits
                == tuple(range(len(self.logical_to_physical_qubits)))
                else "internal_physical_requires_mapping"
            ),
            "rank_ownership": self.shard_state.summary(),
            "local_state_bytes": int(
                self.shard_state.amplitudes.numel()
                * self.shard_state.amplitudes.element_size()
            ),
            "peak_scratch_bytes": self.peak_scratch_bytes,
            "scratch_accounting": "peak_live_amplitude_tensors_including_output_buffer",
            "kernel_dispatch": self.kernel_dispatch_evidence.summary(),
            "local_gate_count": self.local_gate_count,
            "local_diagonal_gate_count": self.local_diagonal_gate_count,
            "distributed_gate_count": self.distributed_gate_count,
            "executed_distributed_segment_count": self.executed_distributed_segment_count,
            "fused_cross_shard_regions": self.fused_cross_shard_regions,
            "fused_cross_shard_gate_count": self.fused_cross_shard_gate_count,
            "cross_shard_fusion_enabled": self.cross_shard_fusion_enabled,
            "exchange_workspace_allocation_count": self.exchange_workspace_allocation_count,
            "exchange_workspace_reuse_count": self.exchange_workspace_reuse_count,
            "exchange_workspace_reserved_bytes": self.exchange_workspace_reserved_bytes,
            "exchange_pipeline_prefetch_count": self.exchange_pipeline_prefetch_count,
            "exchange_pipelined_gate_count": self.exchange_pipelined_gate_count,
            "exchange_pipeline_enabled": self.exchange_pipeline_enabled,
            "exchange_subgroup_pipelined_gate_count": self.exchange_subgroup_pipelined_gate_count,
            "communication_count": self.communication_count,
            "communication_bytes": self.communication_bytes,
            "intra_node_communication_count": self.intra_node_communication_count,
            "intra_node_communication_bytes": self.intra_node_communication_bytes,
            "inter_node_communication_count": self.inter_node_communication_count,
            "inter_node_communication_bytes": self.inter_node_communication_bytes,
            "communication_primitive": "torch.distributed.collective",
            "full_state_materialization": False,
            "scalability_claim_allowed": False,
            "release_gate_allowed": False,
            "blockers": tuple(
                dict.fromkeys(
                    (
                        "forward_only_no_sharded_backward_or_optimizer",
                        *self.distributed_identity.claim_blockers_for(self.backend),
                    )
                )
            ),
        }
