"""Native PyTorch reverse mode over rank-local statevector shards."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.distributed as dist

from flagquantum.compute.local import resolve_platform_device
from flagquantum.core.ir.circuit import CircuitIR, ensure_circuit_ir
from flagquantum.runtime.distributed import placement as _placement
from flagquantum.runtime.distributed.scope_state import (
    _collective_backend,
    _collective_enabled,
    _collective_rank,
    _collective_world_size,
    _resolve_process_group,
)

from ....simulation.kernels.native_cpu import (
    compact_cpu_cx_adjoint_auxiliary_bytes,
    native_cpu_cx_adjoint_inplace_available,
    use_compact_cpu_cx_adjoint_cycles,
)
from .checkpointing import StatevectorCheckpointPolicy, resolve_checkpoint_policy
from .forward import communication_aware_qubit_layout
from .forward_executor import execute_torch_distributed_statevector
from .gradient_reduction import OWNER_SHARDED_REDUCE_SCATTER, REPLICATED_ALL_REDUCE
from .layout import (
    schedule_statevector_dependency_dag,
)
from .models import StatevectorShardState
from .planning import plan_distributed_statevector
from .reverse_support import (
    BackwardExecutionEvidence,
    ParameterGradientOwnership,
    _bind_parameters,
    _persistent_wire_layout_enabled,
    _reverse_chunk_amplitudes,
)
from .reverse_template import prepare_adjoint_ir_template


def _communication_aware_layout_enabled() -> bool:
    return os.getenv("FQ_STATEVECTOR_COMM_AWARE_LAYOUT", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


def _longest_cx_run(ir: CircuitIR) -> int:
    """Return the longest consecutive CNOT segment in an execution IR."""

    longest = 0
    current = 0
    for instruction in ir.instructions:
        if instruction.name == "cx":
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _communication_aware_qubit_layout(
    ir: CircuitIR,
    *,
    observable_qubits: tuple[int, ...],
    world_size: int,
    local_world_size: int,
) -> tuple[CircuitIR, tuple[int, ...], tuple[int, ...]]:
    """Use the shared alignment-aware layout for differentiable execution."""

    if not _communication_aware_layout_enabled():
        identity = tuple(range(ir.n_wires))
        return ir, observable_qubits, identity
    remapped, permutation = communication_aware_qubit_layout(
        ir,
        world_size=world_size,
        local_world_size=local_world_size,
        preferred_local_qubits=observable_qubits,
        optimization_target="training_step",
    )
    return (
        remapped,
        tuple(permutation[qubit] for qubit in observable_qubits),
        permutation,
    )


def _parameter_layout(
    ir: CircuitIR,
) -> tuple[tuple[torch.Tensor, ...], tuple[tuple[int, str, int], ...], tuple[int, ...]]:
    parameters: list[torch.Tensor] = []
    identities: dict[
        tuple[int, torch.device, torch.dtype, int, tuple[int, ...], tuple[int, ...]],
        int,
    ] = {}
    slots: list[tuple[int, str, int]] = []
    occurrences: list[int] = []
    for instruction_index, instruction in enumerate(ir.instructions):
        for name, value in instruction.params.items():
            if not isinstance(value, torch.Tensor) or not value.requires_grad:
                continue
            owner = value._base if value._base is not None else value
            identity = (
                id(owner),
                value.device,
                value.dtype,
                value.data_ptr(),
                tuple(value.shape),
                tuple(value.stride()),
            )
            parameter_index = identities.get(identity)
            if parameter_index is None:
                parameter_index = len(parameters)
                identities[identity] = parameter_index
                parameters.append(value)
                occurrences.append(0)
            occurrences[parameter_index] += 1
            slots.append((instruction_index, str(name), parameter_index))
    if not parameters:
        raise ValueError("sharded reverse mode requires at least one trainable tensor")
    return tuple(parameters), tuple(slots), tuple(occurrences)


def _normalize_z_observable_terms(
    terms: Sequence[tuple[float, Sequence[int]]], *, n_qubits: int
) -> tuple[tuple[float, tuple[int, ...]], ...]:
    """Validate the exact weighted Z/ZZ observable supported by adjoint mode."""

    normalized: list[tuple[float, tuple[int, ...]]] = []
    for coefficient, raw_qubits in terms:
        value = float(coefficient)
        qubits = tuple(raw_qubits)
        if not math.isfinite(value):
            raise ValueError("observable coefficients must be finite")
        if any(type(qubit) is not int for qubit in qubits):
            raise TypeError("observable qubits must be integers")
        if len(qubits) not in {1, 2}:
            raise ValueError("statevector adjoint supports only Z and ZZ terms")
        if len(set(qubits)) != len(qubits):
            raise ValueError("an observable term cannot repeat a qubit")
        if any(qubit < 0 or qubit >= n_qubits for qubit in qubits):
            raise ValueError("observable term qubit is outside the circuit")
        normalized.append((value, tuple(sorted(qubits))))
    if not normalized:
        raise ValueError("observable_terms must contain at least one Z or ZZ term")
    return tuple(normalized)


@dataclass(frozen=True)
class TorchDistributedStatevectorGradientResult:
    value: torch.Tensor
    parameters: tuple[torch.Tensor, ...]
    ownership: tuple[ParameterGradientOwnership, ...]
    checkpoint_policy: StatevectorCheckpointPolicy
    world_size: int
    local_world_size: int
    node_count: int
    backend: str
    rank: int
    local_amplitudes: int
    total_amplitudes: int
    logical_to_physical_qubits: tuple[int, ...]
    observable_qubits: tuple[int, ...]
    observable_terms: tuple[tuple[float, tuple[int, ...]], ...]
    layout_optimization_target: str
    backward_evidence: BackwardExecutionEvidence

    def backward(self) -> None:
        torch.autograd.backward(self.value)

    def summary(self) -> dict[str, Any]:
        ready = self.backward_evidence.status == "completed"
        backward_semantics = (
            "sharded_across_ranks"
            if ready and self.world_size > 1
            else "single_device_fast_path" if ready else self.backward_evidence.status
        )
        # The gradient scheme is read from what the reduction actually did, so a
        # replicated all-reduce and an owner-sharded reduce-scatter cannot be
        # reported as one another by a literal beside them.
        scheme = self.backward_evidence.gradient_reduction_scheme
        replicated = scheme == REPLICATED_ALL_REDUCE
        if not ready:
            gradient_distribution = "pending"
            gradient_reduction = "pending"
        elif self.world_size == 1:
            gradient_distribution = "local"
            gradient_reduction = "local"
        elif replicated:
            gradient_distribution = "replicated_after_all_reduce"
            gradient_reduction = "all_reduce_sum"
        else:
            gradient_distribution = "owner_sharded_reduce_scatter"
            gradient_reduction = "reduce_scatter_sum"
        ownership = tuple(
            {
                "parameter": item.parameter,
                "owner_rank": item.owner_rank,
                "occurrence_count": item.occurrence_count,
                "reduction": item.reduction if ready else "pending",
                "reduction_count": (
                    self.backward_evidence.reduction_counts[index] if ready else 0
                ),
                "participating_ranks": (
                    self.backward_evidence.participating_ranks if ready else ()
                ),
                "distribution": item.distribution if ready else "pending",
            }
            for index, item in enumerate(self.ownership)
        )
        return {
            "executor": "pytorch_native_sharded_statevector_reverse_v1",
            "world_size": self.world_size,
            "local_world_size": self.local_world_size,
            "node_count": self.node_count,
            "backend": self.backend,
            "logical_to_physical_wires": self.logical_to_physical_qubits,
            "layout_optimization_target": self.layout_optimization_target,
            "gradient_method": "statevector_adjoint",
            "observable_profile": (
                "sum_of_single_wire_pauli_z_terms"
                if all(
                    coefficient == 1.0 and len(qubits) == 1
                    for coefficient, qubits in self.observable_terms
                )
                else "weighted_z_zz_hamiltonian"
            ),
            "observable_wires": self.observable_qubits,
            "observable_terms": self.observable_terms,
            "distribution_semantics": (
                "sharded_across_ranks"
                if self.world_size > 1
                else "single_device_fast_path"
            ),
            "rank_ownership": {
                "rank": self.rank,
                "local_amplitudes": self.local_amplitudes,
                "total_amplitudes": self.total_amplitudes,
                "full_state_owned": self.local_amplitudes == self.total_amplitudes,
            },
            "forward_distribution_semantics": (
                "sharded_across_ranks"
                if self.world_size > 1
                else "single_device_fast_path"
            ),
            "backward_distribution_semantics": backward_semantics,
            "backward_status": self.backward_evidence.status,
            "backward_error": self.backward_evidence.error,
            "parameter_gradient_ready": ready,
            "gradient_ownership_semantics": (
                "sharded_across_ranks"
                if ready and not replicated and self.world_size > 1
                else (
                    "reduced_across_ranks"
                    if ready and self.world_size > 1
                    else "local" if ready else "pending"
                )
            ),
            "gradient_reduction_scheme": scheme,
            "gradient_distribution": gradient_distribution,
            "gradient_reduction": gradient_reduction,
            "parameter_ownership": ownership,
            "checkpoint_policy": self.checkpoint_policy.__dict__,
            "local_state_bytes": self.local_amplitudes * self.value.element_size() * 2,
            "peak_backward_scratch_bytes": self.backward_evidence.peak_scratch_bytes,
            "backward_communication_count": self.backward_evidence.communication_count,
            "backward_communication_bytes": self.backward_evidence.communication_bytes,
            "gradient_collective_count": (
                self.backward_evidence.gradient_collective_count
            ),
            "gradient_collective_bytes": (
                self.backward_evidence.gradient_collective_bytes
            ),
            "async_gradient_collective_count": (
                self.backward_evidence.async_gradient_collective_count
            ),
            "overlapped_gradient_collective_count": (
                self.backward_evidence.overlapped_gradient_collective_count
            ),
            "persistent_layout_enabled": self.backward_evidence.persistent_layout_enabled,
            "persistent_layout_swap_count": (
                self.backward_evidence.persistent_layout_swap_count
            ),
            "persistent_layout_swap_bytes": (
                self.backward_evidence.persistent_layout_swap_bytes
            ),
            "persistent_layout_buffer_allocation_count": (
                self.backward_evidence.persistent_layout_buffer_allocation_count
            ),
            "persistent_layout_buffer_reserved_bytes": (
                self.backward_evidence.persistent_layout_buffer_reserved_bytes
            ),
            "persistent_inplace_local_enabled": (
                self.backward_evidence.persistent_inplace_local_enabled
            ),
            "analytic_rotation_derivative_count": (
                self.backward_evidence.analytic_rotation_derivative_count
            ),
            "fused_parameter_adjoint_count": (
                self.backward_evidence.fused_parameter_adjoint_count
            ),
            "backward_intra_node_communication_count": (
                self.backward_evidence.intra_node_communication_count
            ),
            "backward_intra_node_communication_bytes": (
                self.backward_evidence.intra_node_communication_bytes
            ),
            "backward_inter_node_communication_count": (
                self.backward_evidence.inter_node_communication_count
            ),
            "backward_inter_node_communication_bytes": (
                self.backward_evidence.inter_node_communication_bytes
            ),
            "saved_forward_state_reused": self.backward_evidence.saved_forward_state_reused,
            "backward_checkpoint_count": self.backward_evidence.checkpoint_count,
            "backward_rematerialized_gate_count": (
                self.backward_evidence.rematerialized_gate_count
            ),
            "backward_exchange_chunk_amplitudes": (
                self.backward_evidence.exchange_chunk_amplitudes
            ),
            "backward_exchange_chunk_bytes": self.backward_evidence.exchange_chunk_bytes,
            "backward_exchange_workspace_allocation_count": (
                self.backward_evidence.exchange_workspace_allocation_count
            ),
            "backward_exchange_workspace_reuse_count": (
                self.backward_evidence.exchange_workspace_reuse_count
            ),
            "backward_exchange_workspace_reserved_bytes": (
                self.backward_evidence.exchange_workspace_reserved_bytes
            ),
            "backward_exchange_pipeline_prefetch_count": (
                self.backward_evidence.exchange_pipeline_prefetch_count
            ),
            "kernel_dispatch": self.backward_evidence.kernel_dispatch_evidence.summary(),
            "backward_uses_full_state_replay": False,
            "full_state_materialization": False,
            "optimizer_update_ready": False,
            "scalability_claim_allowed": False,
            "release_gate_allowed": False,
            "blockers": ("sharded_optimizer_update_pending",),
        }


class _ShardedAutogradContext(Protocol):
    ir: CircuitIR
    slots: tuple[tuple[int, str, int], ...]
    policy: StatevectorCheckpointPolicy
    observable_terms: tuple[tuple[float, tuple[int, ...]], ...]
    device: torch.device
    process_group: Any | None
    evidence: BackwardExecutionEvidence
    forward_shard_state: StatevectorShardState | None
    forward_observable_weights: torch.Tensor | None
    forward_inter_node_ket_checkpoints: tuple[tuple[int, int, torch.Tensor], ...]
    owners: Sequence[int] | None

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, ...]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _ShardedStatevectorExpectation(torch.autograd.Function):
    """Rematerializing custom-autograd boundary; no global state is saved."""

    @staticmethod
    def forward(
        ctx: _ShardedAutogradContext,
        ir: CircuitIR,
        slots: tuple[tuple[int, str, int], ...],
        policy: StatevectorCheckpointPolicy,
        observable_terms: tuple[tuple[float, tuple[int, ...]], ...],
        device: torch.device,
        process_group: Any | None,
        evidence: BackwardExecutionEvidence,
        owners: Sequence[int] | None,
        *parameters: torch.Tensor,
    ) -> torch.Tensor:
        from .reverse_adjoint import _local_expectation_z_hamiltonian_and_weights

        ctx.slots = slots
        ctx.policy = policy
        ctx.observable_terms = observable_terms
        ctx.device = device
        ctx.process_group = process_group
        ctx.evidence = evidence
        ctx.owners = None if owners is None else tuple(int(item) for item in owners)
        ctx.save_for_backward(*parameters)
        bound = _bind_parameters(ir, slots, parameters)
        # Retain the parameter-free template; backward binds only saved tensors into
        # a fresh IR and never depends on a cached tensor or autograd graph.
        ctx.ir = ir
        dtype = (
            torch.complex128
            if any(parameter.dtype == torch.float64 for parameter in parameters)
            else torch.complex64
        )
        result = execute_torch_distributed_statevector(
            bound,
            device=device,
            dtype=dtype,
            process_group=process_group,
            persistent_qubit_layout=(
                _persistent_wire_layout_enabled()
                and policy.strategy == "reversible_adjoint"
            ),
        )
        ctx.forward_shard_state = (
            result.shard_state if policy.strategy == "reversible_adjoint" else None
        )
        ctx.forward_inter_node_ket_checkpoints = (
            result.persistent_inter_node_ket_checkpoints
            if policy.strategy == "reversible_adjoint"
            else ()
        )
        physical_terms = tuple(
            (
                coefficient,
                tuple(result.logical_to_physical_qubits[qubit] for qubit in qubits),
            )
            for coefficient, qubits in observable_terms
        )
        value, observable_weights = _local_expectation_z_hamiltonian_and_weights(
            result.shard_state,
            plan=result.plan,
            n_wires=ir.n_wires,
            terms=physical_terms,
        )
        ctx.forward_observable_weights = (
            observable_weights if policy.strategy == "reversible_adjoint" else None
        )
        if (
            _collective_enabled(process_group)
            and dist.get_world_size(process_group) > 1
        ):
            dist.all_reduce(value, op=dist.ReduceOp.SUM, group=process_group)
        return value

    @staticmethod
    def backward(
        ctx: _ShardedAutogradContext, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        from .reverse_adjoint import _explicit_sharded_adjoint

        evidence = ctx.evidence
        evidence.status = "running"
        evidence.error = None
        evidence.participating_ranks = ()
        evidence.communication_count = 0
        evidence.communication_bytes = 0
        evidence.gradient_collective_count = 0
        evidence.gradient_collective_bytes = 0
        evidence.async_gradient_collective_count = 0
        evidence.overlapped_gradient_collective_count = 0
        evidence.persistent_layout_enabled = False
        evidence.persistent_layout_swap_count = 0
        evidence.persistent_layout_swap_bytes = 0
        evidence.persistent_layout_buffer_allocation_count = 0
        evidence.persistent_layout_buffer_reserved_bytes = 0
        evidence.persistent_inplace_local_enabled = False
        evidence.analytic_rotation_derivative_count = 0
        evidence.fused_parameter_adjoint_count = 0
        evidence.peak_scratch_bytes = 0
        evidence.saved_forward_state_reused = False
        evidence.checkpoint_count = 0
        evidence.rematerialized_gate_count = 0
        evidence.exchange_workspace_allocation_count = 0
        evidence.exchange_workspace_reuse_count = 0
        evidence.exchange_workspace_reserved_bytes = 0
        evidence.exchange_pipeline_prefetch_count = 0
        evidence.intra_node_communication_count = 0
        evidence.intra_node_communication_bytes = 0
        evidence.inter_node_communication_count = 0
        evidence.inter_node_communication_bytes = 0
        evidence.exchange_chunk_amplitudes = _reverse_chunk_amplitudes()
        complex_element_bytes = (
            16
            if any(parameter.dtype == torch.float64 for parameter in ctx.saved_tensors)
            else 8
        )
        evidence.exchange_chunk_bytes = (
            evidence.exchange_chunk_amplitudes * complex_element_bytes
        )
        evidence.reduction_counts[:] = [0] * len(evidence.reduction_counts)
        try:
            with torch.enable_grad():
                gradients = _explicit_sharded_adjoint(
                    ctx.ir,
                    ctx.slots,
                    ctx.saved_tensors,
                    observable_terms=ctx.observable_terms,
                    device=ctx.device,
                    policy=ctx.policy,
                    process_group=ctx.process_group,
                    evidence=evidence,
                    saved_final_state=ctx.forward_shard_state,
                    saved_observable_weights=ctx.forward_observable_weights,
                    saved_inter_node_ket_checkpoints=(
                        ctx.forward_inter_node_ket_checkpoints
                    ),
                    owners=ctx.owners,
                )
            ctx.forward_shard_state = None
            ctx.forward_observable_weights = None
            ctx.forward_inter_node_ket_checkpoints = ()
            world_size = _collective_world_size(ctx.process_group)
            if world_size > 1:
                rank = _collective_rank(ctx.process_group)
                local_rank = torch.tensor([rank], dtype=torch.int64, device=ctx.device)
                gathered = [torch.empty_like(local_rank) for _ in range(world_size)]
                dist.all_gather(gathered, local_rank, group=ctx.process_group)
                evidence.communication_count += 1
                evidence.communication_bytes += (
                    local_rank.numel() * local_rank.element_size()
                )
                evidence.participating_ranks = tuple(
                    sorted(int(item.item()) for item in gathered)
                )
            else:
                evidence.participating_ranks = (0,)
            scaled = tuple(item * grad_output.to(item.device) for item in gradients)
            # One place labels every gradient from the scheme the reduction
            # recorded, so the per-parameter distribution cannot disagree with
            # the collective that produced it.
            for item in evidence.ownership:
                item.participating_ranks = evidence.participating_ranks
                if world_size == 1:
                    item.reduction = "local"
                    item.distribution = "local"
                elif evidence.gradient_reduction_scheme == (
                    OWNER_SHARDED_REDUCE_SCATTER
                ):
                    item.reduction = "reduce_scatter_sum"
                    item.distribution = (
                        "owner_sharded_across_ranks"
                        if item.owner_rank == rank
                        else "reduced_away_to_owner_rank"
                    )
                else:
                    item.reduction = "all_reduce_sum"
                    item.distribution = "replicated_after_all_reduce"
            evidence.status = "completed"
        except Exception as error:
            evidence.status = "failed"
            evidence.error = f"{type(error).__name__}: {error}"
            for item in evidence.ownership:
                item.reduction = "failed"
                item.distribution = "failed"
            raise
        # One gradient slot per forward argument: the seven non-tensor
        # arguments passed before the parameters, then the parameters.
        return (None, None, None, None, None, None, None, None, *scaled)


def execute_torch_distributed_statevector_reverse(
    circuit_or_ir: Any,
    *,
    observable_qubit: int = 0,
    observable_qubits: Sequence[int] | None = None,
    observable_terms: Sequence[tuple[float, Sequence[int]]] | None = None,
    checkpoint_policy: StatevectorCheckpointPolicy | None = None,
    device: torch.device | str | None = None,
    process_group: Any | None = None,
    owners: Sequence[int] | None = None,
) -> TorchDistributedStatevectorGradientResult:
    """Return a differentiable weighted Z/ZZ expectation.

    Args:
        owners: One owner rank per parameter, or ``None`` for the default
            replicated reduction. With owners declared, gradients are reduced
            onto the rank that owns them and every other rank's local buffer is
            zeroed, so the backward reports owner-sharded gradient ownership
            because that is the collective that ran.

    Raises:
        ValueError: ``owners`` does not name exactly one rank per parameter.
    """

    ir = ensure_circuit_ir(circuit_or_ir)
    process_group = _resolve_process_group(process_group)
    if observable_terms is None:
        selected_observable_qubits = (
            (observable_qubit,)
            if observable_qubits is None
            else tuple(observable_qubits)
        )
        selected_observable_terms = _normalize_z_observable_terms(
            tuple((1.0, (qubit,)) for qubit in selected_observable_qubits),
            n_qubits=ir.n_wires,
        )
    else:
        if observable_qubits is not None:
            raise ValueError("provide observable_qubits or observable_terms, not both")
        selected_observable_terms = _normalize_z_observable_terms(
            observable_terms, n_qubits=ir.n_wires
        )
        selected_observable_qubits = tuple(
            sorted(
                {qubit for _, qubits in selected_observable_terms for qubit in qubits}
            )
        )
    backend = _collective_backend(process_group) or "single_process"
    requested_policy = checkpoint_policy or StatevectorCheckpointPolicy()
    world_size = _collective_world_size(process_group)
    rank = _collective_rank(process_group)
    local_world_size = _placement.resolve_local_world_size(
        world_size, subgroup=process_group is not None
    )
    (
        execution_ir,
        _,
        execution_mapping,
    ) = _communication_aware_qubit_layout(
        ir,
        observable_qubits=selected_observable_qubits,
        world_size=world_size,
        local_world_size=local_world_size,
    )
    if _persistent_wire_layout_enabled() and world_size > 1:
        execution_ir = schedule_statevector_dependency_dag(
            execution_ir, world_size=world_size
        )
    parameters, slots, occurrences = _parameter_layout(execution_ir)
    execution_template = prepare_adjoint_ir_template(execution_ir, slots)
    if device is None:
        device = (
            resolve_platform_device("cuda")
            if backend == "nccl"
            else parameters[0].device
        )
    resolved_device = torch.device(device)
    complex_bytes = (
        16 if any(parameter.dtype == torch.float64 for parameter in parameters) else 8
    )
    plan = plan_distributed_statevector(
        execution_ir,
        world_size=world_size,
        local_world_size=local_world_size,
        complex_bytes=complex_bytes,
    )
    contains_local_cx = world_size == 1 and any(
        instruction.name == "cx" for instruction in execution_ir.instructions
    )
    longest_local_cx_run = _longest_cx_run(execution_ir) if contains_local_cx else 0
    compact_cpu_cx_cycles_available = (
        resolved_device.type == "cpu"
        and use_compact_cpu_cx_adjoint_cycles(
            longest_local_cx_run,
            plan.n_qubits,
        )
    )
    policy = resolve_checkpoint_policy(
        requested_policy,
        local_state_bytes=plan.shards[rank].local_state_bytes,
        device=resolved_device,
        instruction_count=len(execution_ir.instructions),
        contains_local_cx=contains_local_cx,
        low_memory_cpu_cx_available=(
            contains_local_cx
            and resolved_device.type == "cpu"
            and native_cpu_cx_adjoint_inplace_available()
        ),
        compact_cpu_cx_auxiliary_bytes=(
            compact_cpu_cx_adjoint_auxiliary_bytes(plan.n_qubits)
            if compact_cpu_cx_cycles_available
            else 0
        ),
    )
    if owners is not None and len(owners) != len(parameters):
        raise ValueError(
            "owner-sharded backward needs one owner per parameter, "
            f"received {len(owners)} owners for {len(parameters)} parameters"
        )
    ownership = tuple(
        ParameterGradientOwnership(
            parameter=f"parameter:{index}",
            owner_rank=None if owners is None else int(owners[index]),
            occurrence_count=occurrences[index],
            reduction="pending",
            participating_ranks=(),
            distribution="pending",
        )
        for index in range(len(parameters))
    )
    evidence = BackwardExecutionEvidence(
        reduction_counts=[0] * len(parameters), ownership=ownership
    )
    apply: Callable[..., object] = _ShardedStatevectorExpectation.apply
    value = apply(
        execution_template,
        slots,
        policy,
        tuple(
            (
                coefficient,
                tuple(execution_mapping[qubit] for qubit in qubits),
            )
            for coefficient, qubits in selected_observable_terms
        ),
        resolved_device,
        process_group,
        evidence,
        owners,
        *parameters,
    )
    if not isinstance(value, torch.Tensor):
        raise TypeError("statevector reverse autograd must return a tensor")
    return TorchDistributedStatevectorGradientResult(
        value=value,
        parameters=parameters,
        ownership=ownership,
        checkpoint_policy=policy,
        world_size=world_size,
        local_world_size=plan.local_world_size,
        node_count=plan.node_count,
        backend=str(backend),
        rank=rank,
        local_amplitudes=plan.shards[rank].local_amplitudes,
        total_amplitudes=plan.total_amplitudes,
        logical_to_physical_qubits=execution_mapping,
        observable_qubits=selected_observable_qubits,
        observable_terms=selected_observable_terms,
        layout_optimization_target="training_step",
        backward_evidence=evidence,
    )


__all__ = (
    "ParameterGradientOwnership",
    "BackwardExecutionEvidence",
    "StatevectorCheckpointPolicy",
    "TorchDistributedStatevectorGradientResult",
    "execute_torch_distributed_statevector_reverse",
    "resolve_checkpoint_policy",
)
