"""PyTorch-native rank-local distributed statevector forward execution."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.runtime._env import env_int
from flagquantum.runtime.distributed.scope_state import (
    _collective_enabled,
    _collective_world_size,
    _group_global_rank,
    _resolve_process_group,
)
from flagquantum.simulation.kernels.dispatch import (
    _load_cataloged_kernel,
    _load_cataloged_tensor_kernel,
)
from flagquantum.simulation.statevector.diagonal_matrix_dispatch import (
    _apply_diagonal_matrix,
)

from ....simulation.statevector.index_basis import (
    _basis_indices_for_wires,
    _basis_offset,
    _wire_mask,
    _zero_basis_local_indices,
)
from ....simulation.statevector.operations import (
    _apply_diagonal_gate_eager,
    _apply_local_gate_eager,
    _apply_matrix,
    _combine_gate_basis_blocks_eager,
    _combine_rank_pair_gate_eager,
)
from ...distributed.identity import DistributedIdentity
from .control_subspace_dispatch import _triton_control_subspace_tensor_decisions
from .environment import mode
from .errors import FullStateMaterializationError
from .kernel_dispatch import KernelDecision, KernelDispatchEvidence
from .local_gate_dispatch import (
    _flat_local_address_supported,
    _triton_local_1q_decision,
)
from .models import DistributedStatevectorPlan, StatevectorShardState
from .program_cache import remapped_program

_COMMUNICATION_LAYOUT_CACHE: dict[tuple[Any, ...], tuple[int, ...]] = {}
_COMMUNICATION_LAYOUT_CACHE_LIMIT = 128


def _runtime_index_validation_enabled() -> bool:
    return os.getenv("FQ_STATEVECTOR_VALIDATE_INDICES", "0").strip().lower() in {
        "1",
        "true",
        "on",
        "yes",
    }


def _single_process_cpu_direct_enabled() -> bool:
    """Use native local layouts instead of distributed gather kernels on one CPU."""

    raw = os.getenv(
        "FQ_STATEVECTOR_CPU_DIRECT_LOCAL",
        os.getenv("FQ_STATEVECTOR_ADJOINT_CPU_DIRECT", "1"),
    )
    return raw.strip().lower() not in {"0", "false", "off", "no"}


def _local_block_fusion_enabled() -> bool:
    if mode() == "portable":
        return False
    return os.getenv("FQ_STATEVECTOR_LOCAL_BLOCK_FUSION", "1").strip().lower() in {
        "1",
        "true",
        "on",
        "yes",
    }


def _local_block_fusion_width() -> int:
    value = env_int("FQ_STATEVECTOR_LOCAL_BLOCK_FUSION_WIDTH", 3)
    if value not in {2, 3, 4}:
        raise ValueError("FQ_STATEVECTOR_LOCAL_BLOCK_FUSION_WIDTH must be 2, 3, or 4")
    return value


def _cross_shard_cx_packing_enabled() -> bool:
    return os.getenv("FQ_STATEVECTOR_CROSS_SHARD_CX_PACK", "1").strip().lower() in {
        "1",
        "true",
        "on",
        "yes",
    }


def _topology_aware_rank_bits_enabled() -> bool:
    return os.getenv(
        "FQ_STATEVECTOR_TOPOLOGY_AWARE_RANK_BITS", "1"
    ).strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


def _ket_checkpoint_mode() -> str:
    value = (
        os.getenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
        .strip()
        .lower()
    )
    if value in {"0", "false", "off", "no"}:
        return "off"
    if value in {"all", "inter_node"}:
        return value
    return "inter_node"


def communication_aware_qubit_layout(
    ir: CircuitIR,
    *,
    world_size: int,
    local_world_size: int | None = None,
    preferred_local_qubits: Sequence[int] = (),
    optimization_target: str = "forward",
) -> tuple[CircuitIR, tuple[int, ...]]:
    """Relabel qubits to minimize forward or full-training-step communication.

    ``local_world_size`` is the placement the plan resolved, passed rather than
    read from ``LOCAL_WORLD_SIZE``: that variable describes the world torchrun
    was handed, so a subgroup run reports a two-node world as single-node, and an
    unlaunched process would let ambient environment decide which qubit carries
    the rank bit. Omitting it assumes one node, the placement-free choice.
    """

    rank_bits = int(world_size).bit_length() - 1
    identity = tuple(range(ir.n_wires))
    if optimization_target not in {"forward", "training_step"}:
        raise ValueError("optimization_target must be forward or training_step")
    if world_size <= 1 or world_size & (world_size - 1) or rank_bits >= ir.n_wires:
        return ir, identity
    preferred = {int(qubit) for qubit in preferred_local_qubits}
    if local_world_size is None:
        local_world_size = int(world_size)
    else:
        local_world_size = int(local_world_size)
    if local_world_size < 1:
        raise ValueError("local_world_size must be a positive rank count")
    topology_aware = (
        _topology_aware_rank_bits_enabled() and world_size > local_world_size
    )
    cache_key = (
        ir.n_wires,
        int(world_size),
        local_world_size,
        topology_aware,
        optimization_target,
        tuple(sorted(preferred)),
        tuple(
            (
                instruction.name,
                tuple(map(int, instruction.wires)),
                tuple(
                    isinstance(value, torch.Tensor) and value.requires_grad
                    for value in instruction.params.values()
                ),
            )
            for instruction in ir.instructions
        ),
    )
    permutation = _COMMUNICATION_LAYOUT_CACHE.get(cache_key)

    if permutation is None:

        def candidate_cost(candidate: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
            sharded = set(candidate)
            local = [qubit for qubit in range(ir.n_wires) if qubit not in sharded]
            physical = {logical: index for index, logical in enumerate(local)}
            cost = 0
            for instruction in ir.instructions:
                if not any(int(qubit) in sharded for qubit in instruction.wires):
                    continue
                width_weight = 2 ** max(0, len(instruction.wires) - 1)
                trainable = any(
                    isinstance(value, torch.Tensor) and value.requires_grad
                    for value in instruction.params.values()
                )
                execution_weight = (
                    (4 if trainable else 3)
                    if optimization_target == "training_step"
                    else 1
                )
                local_qubits = [
                    int(qubit)
                    for qubit in instruction.wires
                    if int(qubit) not in sharded
                ]
                # Subgroup exchange chunks must align to twice the largest local
                # qubit mask.  Account for that directly: moving a sharded endpoint
                # can otherwise turn a bounded chunk into a complete local shard.
                alignment = 1
                if local_qubits:
                    highest_position = max(
                        ir.n_wires - physical[qubit] - 1 - rank_bits
                        for qubit in local_qubits
                    )
                    alignment = 1 << (highest_position + 1)
                cost += width_weight * execution_weight * alignment
            if sharded & preferred:
                cost += 1 << (ir.n_wires + rank_bits + 4)
            return cost, candidate

        selected_sharded_qubits = min(
            combinations(range(ir.n_wires), rank_bits), key=candidate_cost
        )
        sharded_logical = set(selected_sharded_qubits)
        qubit_activity = [0] * ir.n_wires
        for instruction in ir.instructions:
            width_weight = 2 ** max(0, len(instruction.wires) - 1)
            trainable = any(
                isinstance(value, torch.Tensor) and value.requires_grad
                for value in instruction.params.values()
            )
            execution_weight = (
                (4 if trainable else 3) if optimization_target == "training_step" else 1
            )
            for qubit in instruction.wires:
                qubit_activity[int(qubit)] += width_weight * execution_weight
        local_logical = [
            qubit for qubit in range(ir.n_wires) if qubit not in sharded_logical
        ]
        mapping = [0] * ir.n_wires
        for physical, logical in enumerate(local_logical):
            mapping[logical] = physical
        if topology_aware:
            ordered_sharded = sorted(
                sharded_logical, key=lambda qubit: (qubit_activity[qubit], qubit)
            )
        else:
            ordered_sharded = sorted(sharded_logical)
        for offset, logical in enumerate(ordered_sharded):
            mapping[logical] = ir.n_wires - rank_bits + offset
        permutation = tuple(mapping)
        if len(_COMMUNICATION_LAYOUT_CACHE) >= _COMMUNICATION_LAYOUT_CACHE_LIMIT:
            _COMMUNICATION_LAYOUT_CACHE.pop(next(iter(_COMMUNICATION_LAYOUT_CACHE)))
        _COMMUNICATION_LAYOUT_CACHE[cache_key] = permutation
    if permutation == identity:
        return ir, permutation

    instructions, observables, measurements = remapped_program(
        ir, cache_key, permutation
    )
    return (
        # The IR object itself is rebuilt rather than shared: its metadata is a
        # plain mapping, and a caller that edited one would otherwise edit every
        # later execution's copy of it.
        replace(
            ir,
            instructions=instructions,
            observables=observables,
            measurements=measurements,
            metadata={
                **ir.metadata,
                "statevector_logical_to_physical_wires": permutation,
                "statevector_layout_optimization_target": optimization_target,
            },
        ),
        permutation,
    )


def _basis_owner_rank(
    plan: DistributedStatevectorPlan,
    rank: int,
    qubits: Sequence[int],
    basis: int,
) -> int:
    """Resolve a gate-basis owner from static rank-address bits."""

    qubits = tuple(qubits)
    owner = int(rank)
    width = len(qubits)
    for position, qubit in enumerate(qubits):
        if qubit not in plan.sharded_qubits:
            continue
        rank_mask = 1 << (
            len(plan.sharded_qubits) - plan.sharded_qubits.index(int(qubit)) - 1
        )
        bit = (int(basis) >> (width - position - 1)) & 1
        owner = (owner & ~rank_mask) | (bit * rank_mask)
    return owner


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
class TorchDistributedStatevectorResult:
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

    @property
    def n_qubits(self) -> int:
        return int(self.plan.n_qubits)

    @property
    def bsz(self) -> int:
        return int(self.plan.bsz)

    @property
    def device(self) -> torch.device:
        return self.shard_state.amplitudes.device

    def full_state(self) -> torch.Tensor:
        raise FullStateMaterializationError(
            "distributed statevector results are rank-local; full-state "
            "materialization is forbidden on the production executor"
        )

    def _logical_to_physical(self) -> tuple[int, ...]:
        mapping = tuple(
            int(qubit) for qubit in self.logical_to_physical_qubits
        )
        if sorted(mapping) != list(range(self.n_qubits)):
            raise FullStateMaterializationError(
                "logical_to_physical_qubits is not a permutation of "
                f"{self.n_qubits} qubits: {mapping}"
            )
        return mapping

    def _logical_wire_bits(
        self,
        global_indices: torch.Tensor,
        wires: Sequence[int],
        mapping: tuple[int, ...],
    ) -> torch.Tensor:
        bits = torch.zeros(
            global_indices.shape,
            dtype=torch.long,
            device=global_indices.device,
        )
        for wire in wires:
            physical_qubit = mapping[int(wire)]
            bit = (
                global_indices
                >> (self.n_qubits - physical_qubit - 1)
            ) & 1
            bits = (bits << 1) | bit
        return bits

    def _reduce_probability_totals(self, probabilities: torch.Tensor) -> torch.Tensor:
        if self.plan.world_size <= 1:
            return probabilities
        if not _collective_enabled():
            raise FullStateMaterializationError(
                "distributed measurement requires a live fq.distributed scope "
                "or initialized default process group"
            )
        group = _resolve_process_group()
        world_size = _collective_world_size(group)
        if world_size != int(self.plan.world_size):
            raise FullStateMaterializationError(
                f"the process group holds {world_size} ranks but the measurement "
                f"plan was built for {self.plan.world_size}"
            )
        dist.all_reduce(probabilities, op=dist.ReduceOp.SUM, group=group)
        return probabilities

    def marginal_probabilities(self, wires: Sequence[int]) -> torch.Tensor:
        """Return one joint probability marginal in logical qubit order."""

        normalized = tuple(int(wire) for wire in wires)
        if any(not 0 <= wire < self.n_qubits for wire in normalized):
            raise ValueError(
                f"measurement qubits {normalized!r} are outside a "
                f"{self.n_qubits}-qubit circuit"
            )
        if len(set(normalized)) != len(normalized):
            raise ValueError("measurement qubits must be unique")

        amplitudes = self.shard_state.amplitudes
        local_probabilities = amplitudes.abs().square()
        local_count = int(self.shard_state.shard.local_amplitudes)
        global_indices = _storage_global_indices(
            self.shard_state,
            0,
            local_count,
            plan=self.plan,
        )
        outcome_indices = self._logical_wire_bits(
            global_indices,
            normalized,
            self._logical_to_physical(),
        )
        marginal = torch.zeros(
            (self.bsz, 1 << len(normalized)),
            dtype=local_probabilities.dtype,
            device=local_probabilities.device,
        )
        marginal.index_add_(1, outcome_indices, local_probabilities)
        return self._reduce_probability_totals(marginal)

    def probabilities(self) -> torch.Tensor:
        """Return the full computational-basis probability distribution."""

        return self.marginal_probabilities(tuple(range(self.n_qubits)))

    def expectation_z(
        self,
        qubits: Sequence[int] | int | None = None,
    ) -> torch.Tensor:
        """Return Z expectations on the requested logical qubits."""

        if qubits is None:
            wires = tuple(range(self.n_qubits))
        elif isinstance(qubits, int):
            wires = (int(qubits),)
        else:
            wires = tuple(int(qubit) for qubit in qubits)
        if any(not 0 <= wire < self.n_qubits for wire in wires):
            raise ValueError(
                f"measurement qubits {wires!r} are outside a "
                f"{self.n_qubits}-qubit circuit"
            )
        if len(set(wires)) != len(wires):
            raise ValueError("measurement qubits must be unique")

        local_probabilities = self.shard_state.amplitudes.abs().square()
        if not wires:
            return torch.zeros(
                (self.bsz, 0),
                dtype=local_probabilities.dtype,
                device=local_probabilities.device,
            )
        global_indices = _storage_global_indices(
            self.shard_state,
            0,
            int(self.shard_state.shard.local_amplitudes),
            plan=self.plan,
        )
        mapping = self._logical_to_physical()
        expectations: list[torch.Tensor] = []
        for wire in wires:
            bit = (
                global_indices
                >> (self.n_qubits - mapping[wire] - 1)
            ) & 1
            signs = (1 - 2 * bit).to(local_probabilities.dtype)
            expectations.append(local_probabilities @ signs)
        stacked = torch.stack(expectations, dim=-1)
        return self._reduce_probability_totals(stacked)

    def expectation_ps(
        self,
        *,
        z: Sequence[int] | None = None,
        x: Sequence[int] | None = None,
        y: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Return an exact Pauli-product expectation.

        Z products reduce the local basis probabilities. X and Y mix amplitudes
        across ranks, so those requests use the explicit full-state gather path
        and are not part of a rank-local scaling measurement.
        """

        x_wires = tuple(dict.fromkeys(int(wire) for wire in (x or ())))
        y_wires = tuple(dict.fromkeys(int(wire) for wire in (y or ())))
        z_wires = tuple(dict.fromkeys(int(wire) for wire in (z or ())))
        if (
            (set(x_wires) & set(y_wires))
            or (set(x_wires) & set(z_wires))
            or (set(y_wires) & set(z_wires))
        ):
            raise ValueError("A qubit can appear in only one of x, y, or z.")
        all_wires = x_wires + y_wires + z_wires
        if any(not 0 <= wire < self.n_qubits for wire in all_wires):
            raise ValueError(
                f"measurement qubits {all_wires!r} are outside a "
                f"{self.n_qubits}-qubit circuit"
            )
        if x_wires or y_wires:
            from .gather import gather_distributed_statevector

            gathered = gather_distributed_statevector(self)
            from flagquantum.circuit import Circuit

            circuit = Circuit(
                n_qubits=self.n_qubits,
                bsz=self.bsz,
                device=gathered.state.device,
                dtype=gathered.state.dtype,
                inputs=gathered.state,
            )
            return circuit.expectation_ps(
                x=x_wires,
                y=y_wires,
                z=z_wires,
            )

        local_probabilities = self.shard_state.amplitudes.abs().square()
        if not z_wires:
            return torch.ones(
                self.bsz,
                dtype=local_probabilities.dtype,
                device=local_probabilities.device,
            )
        global_indices = _storage_global_indices(
            self.shard_state,
            0,
            int(self.shard_state.shard.local_amplitudes),
            plan=self.plan,
        )
        mapping = self._logical_to_physical()
        parity = torch.zeros(
            global_indices.shape,
            dtype=torch.long,
            device=global_indices.device,
        )
        for wire in z_wires:
            parity ^= (
                global_indices
                >> (self.n_qubits - mapping[wire] - 1)
            ) & 1
        eigenvalues = (1 - 2 * parity).to(local_probabilities.dtype)
        return self._reduce_probability_totals(
            local_probabilities @ eigenvalues
        )

    def sample(
        self,
        shots: int = 1,
        *,
        generator: torch.Generator | None = None,
        format: str = "bits",
    ) -> torch.Tensor:
        """Draw computational-basis samples from the distributed result."""

        if format not in {"bits", "index"}:
            raise ValueError("sample format must be 'bits' or 'index'.")
        if type(shots) is not int or shots <= 0:
            raise ValueError("sample shots must be a positive integer")
        probabilities = self.probabilities()
        probabilities = torch.clamp(probabilities, min=0)
        probabilities = probabilities / probabilities.sum(
            dim=-1,
            keepdim=True,
        )
        indices = torch.multinomial(
            probabilities,
            shots,
            replacement=True,
            generator=generator,
        )
        if format == "index":
            return indices
        shifts = torch.arange(
            self.n_qubits - 1,
            -1,
            -1,
            device=self.device,
        )
        return ((indices.unsqueeze(-1) >> shifts) & 1).to(torch.int64)

    def counts(
        self,
        shots: int,
        *,
        generator: torch.Generator | None = None,
        format: str = "bin",
    ) -> list[dict[str | int, int]]:
        """Return batched computational-basis histograms."""

        if format not in ("bin", "int"):
            raise ValueError("counts format must be 'bin' or 'int'.")
        from flagquantum.simulation._sample_counts import _counts_from_indices

        samples = self.sample(
            shots,
            generator=generator,
            format="index",
        )
        return _counts_from_indices(samples, self.n_qubits, format)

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


def _storage_global_indices(
    shard_state: StatevectorShardState,
    start: int,
    end: int,
    *,
    plan: DistributedStatevectorPlan,
) -> torch.Tensor:
    if shard_state.global_indices.numel():
        return shard_state.global_indices[start:end]
    local = torch.arange(
        start, end, dtype=torch.long, device=shard_state.amplitudes.device
    )
    if plan.distribution == "qubit_address_sharded":
        return (local << len(plan.sharded_qubits)) | shard_state.rank
    return local + shard_state.shard.amplitude_start


def _owner_and_local(
    global_indices: torch.Tensor, *, plan: DistributedStatevectorPlan
) -> tuple[torch.Tensor, torch.Tensor]:
    if plan.distribution == "qubit_address_sharded":
        rank_mask = plan.world_size - 1
        return global_indices & rank_mask, global_indices >> len(plan.sharded_qubits)
    local_count = plan.shards[0].local_amplitudes
    return global_indices // local_count, global_indices.remainder(local_count)


def _independent_tensor_bytes(tensor: torch.Tensor, owner: torch.Tensor) -> int:
    """Return tensor bytes only when it does not alias the owner's storage."""

    if tensor.untyped_storage().data_ptr() == owner.untyped_storage().data_ptr():
        return 0
    return int(tensor.numel() * tensor.element_size())


def _wait_for_exchange(request: Any, device: torch.device) -> None:
    """Wait through a route whose stream-ordering semantics are verified."""

    if device.type == "cuda" and hasattr(request, "block_current_stream"):
        request.block_current_stream()
        return
    request.wait()


def _seeded_output(
    amplitudes: torch.Tensor, output: torch.Tensor | None
) -> torch.Tensor:
    """Return the buffer a partially-covering gate writes, seeded with its input.

    Both a rank-local gate and an exchange gate touch every amplitude they own,
    so their output buffer can be the input buffer itself. A gate that leaves
    some amplitudes alone still needs the untouched values present, which is
    what the seed provides, and a separate buffer keeps them.
    """

    if output is None:
        return amplitudes.clone()
    if output.data_ptr() != amplitudes.data_ptr():
        output.copy_(amplitudes)
    return output


def _vectorized_local_gate(
    shard_state: StatevectorShardState,
    matrix: torch.Tensor,
    qubits: Sequence[int],
    *,
    plan: DistributedStatevectorPlan,
    chunk_amplitudes: int,
    output: torch.Tensor | None = None,
    local_1q: KernelDecision | None = None,
    kernel_dispatch_evidence: KernelDispatchEvidence | None = None,
) -> tuple[StatevectorShardState, int]:
    """Apply owned outputs in tensor chunks without amplitude Python loops."""

    qubits = tuple(int(qubit) for qubit in qubits)
    gate_dim = 2 ** len(qubits)
    matrix = matrix.to(shard_state.amplitudes)
    rank_bits = len(plan.sharded_qubits)
    triton_runtime_supported = bool(
        gate_dim == 2 and shard_state.amplitudes.is_contiguous()
    )
    triton_decision = local_1q or _triton_local_1q_decision(
        runtime_supported=triton_runtime_supported,
        device_type=shard_state.amplitudes.device.type,
        dtype=str(shard_state.amplitudes.dtype).removeprefix("torch."),
        addressable=_flat_local_address_supported(shard_state.amplitudes),
        shape=(
            int(shard_state.amplitudes.shape[0]),
            int(shard_state.amplitudes.shape[1]),
        ),
    )
    if gate_dim == 2 and kernel_dispatch_evidence is not None:
        kernel_dispatch_evidence.record(triton_decision)
    if (
        plan.world_size == 1
        and shard_state.amplitudes.device.type == "cpu"
        and _single_process_cpu_direct_enabled()
    ):
        amplitudes = _apply_matrix(
            shard_state.amplitudes, matrix, qubits, plan.n_qubits
        )
        if output is not None:
            output.copy_(amplitudes)
            amplitudes = output
        return (
            replace(shard_state, amplitudes=amplitudes),
            amplitudes.numel() * amplitudes.element_size(),
        )
    if gate_dim == 2 and triton_decision.accelerated:
        apply_local_1q = _load_cataloged_tensor_kernel(
            triton_decision.require_implementation()
        )

        bit_position = plan.n_qubits - qubits[0] - 1 - rank_bits
        amplitudes = apply_local_1q(
            shard_state.amplitudes,
            matrix,
            bit_position=bit_position,
            output=output,
        )
        output_bytes = amplitudes.numel() * amplitudes.element_size()
        return (
            StatevectorShardState(
                rank=shard_state.rank,
                shard=shard_state.shard,
                amplitudes=amplitudes,
                global_indices=shard_state.global_indices,
            ),
            output_bytes,
        )
    amplitudes, peak = _apply_local_gate_eager(
        shard_state.amplitudes,
        matrix,
        qubits,
        n_wires=plan.n_qubits,
        rank_bits=rank_bits,
        chunk_amplitudes=chunk_amplitudes,
        output=output,
        validate_indices=_runtime_index_validation_enabled(),
    )
    return (
        StatevectorShardState(
            rank=shard_state.rank,
            shard=shard_state.shard,
            amplitudes=amplitudes,
            global_indices=shard_state.global_indices,
        ),
        peak,
    )


def _vectorized_local_cx_gate(
    shard_state: StatevectorShardState,
    qubits: Sequence[int],
    *,
    plan: DistributedStatevectorPlan,
    decision: KernelDecision,
    output: torch.Tensor | None = None,
) -> tuple[StatevectorShardState, int]:
    """Apply a fully local CNOT with no basis-index or matrix temporaries."""

    apply_local_cx = _load_cataloged_tensor_kernel(decision.require_implementation())

    control, target = (int(qubit) for qubit in qubits)
    rank_bits = len(plan.sharded_qubits)
    result = torch.empty_like(shard_state.amplitudes) if output is None else output
    if result.data_ptr() != shard_state.amplitudes.data_ptr():
        result.copy_(shard_state.amplitudes)
    apply_local_cx(
        result,
        control_bit_position=plan.n_qubits - control - 1 - rank_bits,
        target_bit_position=plan.n_qubits - target - 1 - rank_bits,
    )
    return (
        StatevectorShardState(
            rank=shard_state.rank,
            shard=shard_state.shard,
            amplitudes=result,
            global_indices=shard_state.global_indices,
        ),
        result.numel() * result.element_size(),
    )


def _vectorized_local_diagonal_gate(
    shard_state: StatevectorShardState,
    matrix: torch.Tensor,
    qubits: Sequence[int],
    *,
    plan: DistributedStatevectorPlan,
    chunk_amplitudes: int,
    output: torch.Tensor | None = None,
) -> tuple[StatevectorShardState, int]:
    """Apply a diagonal gate rank-locally, including on sharded address bits."""

    if (
        plan.world_size == 1
        and shard_state.amplitudes.device.type == "cpu"
        and _single_process_cpu_direct_enabled()
    ):
        amplitudes = _apply_diagonal_matrix(
            shard_state.amplitudes, matrix, qubits, plan.n_qubits
        )
        if output is not None:
            output.copy_(amplitudes)
            amplitudes = output
        return (
            replace(shard_state, amplitudes=amplitudes),
            amplitudes.numel() * amplitudes.element_size(),
        )

    diagonal = torch.diagonal(matrix.to(shard_state.amplitudes), dim1=-2, dim2=-1)
    out = torch.empty_like(shard_state.amplitudes) if output is None else output
    output_bytes = out.numel() * out.element_size()
    peak = output_bytes
    local_count = shard_state.shard.local_amplitudes
    for start in range(0, local_count, chunk_amplitudes):
        end = min(local_count, start + chunk_amplitudes)
        global_indices = _storage_global_indices(shard_state, start, end, plan=plan)
        _, factor_bytes = _apply_diagonal_gate_eager(
            shard_state.amplitudes[:, start:end],
            diagonal,
            global_indices,
            qubits,
            n_wires=plan.n_qubits,
            output=out[:, start:end],
        )
        peak = max(peak, output_bytes + factor_bytes)
    return (
        StatevectorShardState(
            rank=shard_state.rank,
            shard=shard_state.shard,
            amplitudes=out,
            global_indices=shard_state.global_indices,
        ),
        peak,
    )


def _vectorized_pair_exchange_gate(
    shard_state: StatevectorShardState,
    matrix: torch.Tensor,
    qubit: int,
    *,
    plan: DistributedStatevectorPlan,
    chunk_amplitudes: int,
    process_group: Any | None = None,
    workspace: StatevectorExchangeWorkspace | None = None,
    pipeline: bool = True,
    output: torch.Tensor | None = None,
) -> tuple[StatevectorShardState, int, int, int]:
    """Apply a one-sharded-qubit gate through chunked rank-pair exchange."""

    position = plan.sharded_qubits.index(int(qubit))
    rank_mask = 1 << (len(plan.sharded_qubits) - position - 1)
    peer = shard_state.rank ^ rank_mask
    global_peer = _group_global_rank(process_group, peer)
    rank_basis = (shard_state.rank >> (len(plan.sharded_qubits) - position - 1)) & 1
    matrix = matrix.to(shard_state.amplitudes)
    out = torch.empty_like(shard_state.amplitudes) if output is None else output
    output_bytes = out.numel() * out.element_size()
    local_count = shard_state.shard.local_amplitudes
    communication_count = communication_bytes = peak = 0
    chunks = tuple(
        (start, min(local_count, start + chunk_amplitudes))
        for start in range(0, local_count, chunk_amplitudes)
    )

    def post(
        chunk_index: int,
    ) -> tuple[int, int, torch.Tensor, torch.Tensor, list[Any], int]:
        start, end = chunks[chunk_index]
        local = shard_state.amplitudes[:, start:end].contiguous()
        if plan.world_size == 2:
            gathered = (
                workspace.acquire(
                    local,
                    slot=chunk_index % 2 if pipeline else 0,
                    leading_factor=2,
                )
                if workspace is not None
                else torch.empty(
                    (local.shape[0] * 2, *local.shape[1:]),
                    dtype=local.dtype,
                    device=local.device,
                )
            )
            all_gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            request = all_gather(gathered, local, group=process_group, async_op=True)
            bsz = local.shape[0]
            remote_start = (1 - shard_state.rank) * bsz
            remote = gathered[remote_start : remote_start + bsz]
            return (
                start,
                end,
                local,
                remote,
                [request],
                gathered.numel() * gathered.element_size(),
            )
        remote = (
            workspace.acquire(local, slot=chunk_index % 2 if pipeline else 0)
            if workspace is not None
            else torch.empty_like(local)
        )
        operations = [
            dist.P2POp(dist.isend, local, global_peer, process_group, chunk_index),
            dist.P2POp(dist.irecv, remote, global_peer, process_group, chunk_index),
        ]
        return (
            start,
            end,
            local,
            remote,
            list(dist.batch_isend_irecv(operations)),
            remote.numel() * remote.element_size(),
        )

    current = post(0)
    pipelined = pipeline and workspace is not None and len(chunks) > 1
    if pipelined and workspace is not None:
        workspace.pipelined_gate_count += 1
    for chunk_index in range(len(chunks)):
        start, end, local, remote, requests, exchange_storage_bytes = current
        for request in requests:
            _wait_for_exchange(request, local.device)
        following = None
        if pipelined and workspace is not None and chunk_index + 1 < len(chunks):
            following = post(chunk_index + 1)
            workspace.pipeline_prefetch_count += 1
        updated, numeric_scratch_bytes = _combine_rank_pair_gate_eager(
            local, remote, matrix, rank_basis=rank_basis
        )
        out[:, start:end] = updated
        communication_count += 1
        sent_bytes = local.numel() * local.element_size()
        communication_bytes += sent_bytes
        if workspace is not None:
            workspace.record_peer_exchange(global_peer, sent_bytes)
        peak = max(
            peak,
            output_bytes
            + _independent_tensor_bytes(local, shard_state.amplitudes)
            + exchange_storage_bytes
            + numeric_scratch_bytes,
        )
        if chunk_index + 1 < len(chunks):
            current = following if following is not None else post(chunk_index + 1)
    return (
        StatevectorShardState(
            rank=shard_state.rank,
            shard=shard_state.shard,
            amplitudes=out,
            global_indices=shard_state.global_indices,
        ),
        communication_count,
        communication_bytes,
        peak,
    )


def _vectorized_cross_shard_cx(
    shard_state: StatevectorShardState,
    qubits: Sequence[int],
    *,
    plan: DistributedStatevectorPlan,
    chunk_amplitudes: int,
    process_group: Any | None = None,
    workspace: StatevectorExchangeWorkspace | None = None,
    output: torch.Tensor | None = None,
    kernel_dispatch_evidence: KernelDispatchEvidence | None = None,
) -> tuple[StatevectorShardState, int, int, int]:
    """Apply a CX touching exactly one rank bit with minimal communication."""

    control, target = (int(qubit) for qubit in qubits)
    control_sharded = control in plan.sharded_qubits
    target_sharded = target in plan.sharded_qubits
    if control_sharded == target_sharded:
        raise ValueError("cross-shard CX requires exactly one sharded qubit")

    if control_sharded:
        position = plan.sharded_qubits.index(control)
        rank_shift = len(plan.sharded_qubits) - position - 1
        rank_control = (shard_state.rank >> rank_shift) & 1
        if rank_control == 0:
            amplitudes = _seeded_output(shard_state.amplitudes, output)
            return (
                replace(shard_state, amplitudes=amplitudes),
                0,
                0,
                (amplitudes.numel() * amplitudes.element_size()),
            )
        x_matrix = torch.tensor(
            ((0, 1), (1, 0)),
            dtype=shard_state.amplitudes.dtype,
            device=shard_state.amplitudes.device,
        )
        return_state, scratch = _vectorized_local_gate(
            shard_state,
            x_matrix,
            (target,),
            plan=plan,
            chunk_amplitudes=chunk_amplitudes,
            output=output,
            kernel_dispatch_evidence=kernel_dispatch_evidence,
        )
        return return_state, 0, 0, scratch

    position = plan.sharded_qubits.index(target)
    rank_shift = len(plan.sharded_qubits) - position - 1
    peer = shard_state.rank ^ (1 << rank_shift)
    global_peer = _group_global_rank(process_group, peer)
    out = _seeded_output(shard_state.amplitudes, output)
    output_bytes = out.numel() * out.element_size()
    rank_bits = len(plan.sharded_qubits)
    control_position = plan.n_qubits - control - 1 - rank_bits
    control_mask = 1 << control_position
    active_count = shard_state.shard.local_amplitudes // 2
    active_chunk = max(1, chunk_amplitudes)
    communication_count = communication_bytes = 0
    peak = output_bytes
    pack_decision, unpack_decision = _triton_control_subspace_tensor_decisions(
        shard_state.amplitudes,
        out,
    )
    pack_control_one = (
        _load_cataloged_tensor_kernel(pack_decision.require_implementation())
        if pack_decision.accelerated
        else None
    )
    unpack_control_one = (
        _load_cataloged_kernel(unpack_decision.require_implementation())
        if unpack_decision.accelerated
        else None
    )
    for chunk_index, start in enumerate(range(0, active_count, active_chunk)):
        end = min(active_count, start + active_chunk)
        if pack_control_one is not None:
            local = pack_control_one(
                shard_state.amplitudes,
                bit_position=control_position,
                compressed_start=start,
                compressed_end=end,
            )
            if kernel_dispatch_evidence is not None:
                kernel_dispatch_evidence.record(pack_decision)
            indices = None
        else:
            indices = _zero_basis_local_indices(
                start,
                end,
                (control,),
                n_wires=plan.n_qubits,
                rank_bits=rank_bits,
                device=out.device,
            )
            indices |= control_mask
            local = shard_state.amplitudes[:, indices].contiguous()
            if kernel_dispatch_evidence is not None:
                kernel_dispatch_evidence.record(pack_decision)
        remote = (
            workspace.acquire(local, slot=0)
            if workspace is not None
            else torch.empty_like(local)
        )
        requests = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, local, global_peer, process_group, chunk_index),
                dist.P2POp(dist.irecv, remote, global_peer, process_group, chunk_index),
            ]
        )
        for request in requests:
            _wait_for_exchange(request, local.device)
        if unpack_control_one is not None:
            unpack_control_one(
                remote,
                out,
                bit_position=control_position,
                compressed_start=start,
            )
            if kernel_dispatch_evidence is not None:
                kernel_dispatch_evidence.record(unpack_decision)
        else:
            if indices is None:
                indices = _zero_basis_local_indices(
                    start,
                    end,
                    (control,),
                    n_wires=plan.n_qubits,
                    rank_bits=rank_bits,
                    device=out.device,
                )
                indices |= control_mask
            out[:, indices] = remote
            if kernel_dispatch_evidence is not None:
                kernel_dispatch_evidence.record(unpack_decision)
        communication_count += 1
        sent_bytes = local.numel() * local.element_size()
        communication_bytes += sent_bytes
        if workspace is not None:
            workspace.record_peer_exchange(global_peer, sent_bytes)
        peak = max(
            peak,
            output_bytes
            + local.numel() * local.element_size()
            + remote.numel() * remote.element_size()
            + (0 if indices is None else indices.numel() * indices.element_size()),
        )
    return (
        replace(shard_state, amplitudes=out),
        communication_count,
        communication_bytes,
        peak,
    )


def _vectorized_subgroup_exchange_gate(
    shard_state: StatevectorShardState,
    matrix: torch.Tensor,
    qubits: Sequence[int],
    *,
    plan: DistributedStatevectorPlan,
    chunk_amplitudes: int,
    process_group: Any | None = None,
    workspace: StatevectorExchangeWorkspace | None = None,
    pipeline: bool = True,
    output: torch.Tensor | None = None,
) -> tuple[StatevectorShardState, int, int, int]:
    """Apply a cross-shard gate using chunked subgroup all-to-all exchange."""

    qubits = tuple(int(qubit) for qubit in qubits)
    sharded = tuple(qubit for qubit in qubits if qubit in plan.sharded_qubits)
    local_qubits = tuple(qubit for qubit in qubits if qubit not in plan.sharded_qubits)
    rank_masks = tuple(
        1 << (len(plan.sharded_qubits) - plan.sharded_qubits.index(qubit) - 1)
        for qubit in sharded
    )
    peers = tuple(
        shard_state.rank
        ^ sum(mask for bit, mask in enumerate(rank_masks) if code & (1 << bit))
        for code in range(1, 2 ** len(rank_masks))
    )
    local_count = shard_state.shard.local_amplitudes
    gate_dim = 2 ** len(qubits)
    local_masks = tuple(
        _wire_mask(plan.n_qubits, qubit) >> len(plan.sharded_qubits)
        for qubit in local_qubits
    )
    alignment = 2 * max(local_masks) if local_masks else 1
    scratch_terms = len(peers) + gate_dim
    max_substate_chunk = max(1, (local_count * plan.world_size - 1) // scratch_terms)
    requested = min(chunk_amplitudes, max_substate_chunk)
    chunk_amplitudes = max(alignment, (requested // alignment) * alignment)
    offsets = torch.tensor(
        [_basis_offset(plan.n_qubits, qubits, basis) for basis in range(gate_dim)],
        dtype=torch.long,
        device=shard_state.amplitudes.device,
    )
    rank_bits = len(plan.sharded_qubits)
    local_offsets = offsets >> rank_bits
    local_clear_mask = ~sum(
        _wire_mask(plan.n_qubits, qubit) >> rank_bits for qubit in local_qubits
    )
    clear_mask = ~sum(_wire_mask(plan.n_qubits, qubit) for qubit in qubits)
    matrix = matrix.to(shard_state.amplitudes)
    out = torch.empty_like(shard_state.amplitudes) if output is None else output
    output_bytes = out.numel() * out.element_size()
    communication_count = communication_bytes = peak = 0
    chunks = tuple(
        (start, min(local_count, start + chunk_amplitudes))
        for start in range(0, local_count, chunk_amplitudes)
    )

    def post(
        chunk_index: int,
    ) -> tuple[int, int, torch.Tensor, dict[int, torch.Tensor], list[Any]]:
        start, end = chunks[chunk_index]
        local = shard_state.amplitudes[:, start:end].contiguous()
        received = {
            peer: (
                workspace.acquire(
                    local,
                    slot=((chunk_index % 2) * len(peers) + slot if pipeline else slot),
                )
                if workspace is not None
                else torch.empty_like(local)
            )
            for slot, peer in enumerate(peers)
        }
        operations: list[dist.P2POp] = []
        for peer in peers:
            global_peer = _group_global_rank(process_group, peer)
            operations.extend(
                (
                    dist.P2POp(
                        dist.isend, local, global_peer, process_group, chunk_index
                    ),
                    dist.P2POp(
                        dist.irecv,
                        received[peer],
                        global_peer,
                        process_group,
                        chunk_index,
                    ),
                )
            )
        return (
            start,
            end,
            local,
            received,
            list(dist.batch_isend_irecv(operations)),
        )

    current = post(0)
    pipelined = pipeline and workspace is not None and len(chunks) > 1
    if pipelined and workspace is not None:
        workspace.pipelined_gate_count += 1
        workspace.subgroup_pipelined_gate_count += 1
    for chunk_index in range(len(chunks)):
        start, end, local, received, requests = current
        for request in requests:
            _wait_for_exchange(request, local.device)
        following = None
        if pipelined and workspace is not None and chunk_index + 1 < len(chunks):
            following = post(chunk_index + 1)
            workspace.pipeline_prefetch_count += 1
        sources = {shard_state.rank: local, **received}
        global_out = _storage_global_indices(shard_state, start, end, plan=plan)
        if plan.distribution == "qubit_address_sharded":
            local_out = torch.arange(
                start, end, dtype=torch.long, device=global_out.device
            )
            local_bases = local_out & local_clear_mask
            required = None
        else:
            local_bases = None
            required = (global_out & clear_mask)[:, None] | offsets[None, :]
        output_basis = _basis_indices_for_wires(
            global_out, n_wires=plan.n_qubits, wires=qubits
        )
        basis_inputs = []
        for basis in range(gate_dim):
            if local_bases is not None:
                local_required = local_bases | local_offsets[basis]
            else:
                assert required is not None
                _, local_required = _owner_and_local(required[:, basis], plan=plan)
            owner = _basis_owner_rank(plan, shard_state.rank, qubits, basis)
            local_required = local_required - start
            if _runtime_index_validation_enabled() and (
                int(local_required.min()) < 0
                or int(local_required.max()) >= end - start
            ):
                raise ValueError(
                    "exchange chunk is not aligned to the gate's local qubits"
                )
            basis_inputs.append(sources[owner][:, local_required])
        updated_output, numeric_scratch_bytes = _combine_gate_basis_blocks_eager(
            basis_inputs, matrix, output_basis
        )
        out[:, start:end] = updated_output
        communication_count += len(peers)
        sent_bytes = local.numel() * local.element_size()
        communication_bytes += len(peers) * sent_bytes
        if workspace is not None:
            for peer in peers:
                global_peer = _group_global_rank(process_group, peer)
                workspace.record_peer_exchange(global_peer, sent_bytes)
        peak = max(
            peak,
            output_bytes
            + _independent_tensor_bytes(local, shard_state.amplitudes)
            + sum(value.numel() * value.element_size() for value in received.values())
            + numeric_scratch_bytes,
        )
        if chunk_index + 1 < len(chunks):
            current = following if following is not None else post(chunk_index + 1)
    return (
        StatevectorShardState(
            rank=shard_state.rank,
            shard=shard_state.shard,
            amplitudes=out,
            global_indices=shard_state.global_indices,
        ),
        communication_count,
        communication_bytes,
        peak,
    )
