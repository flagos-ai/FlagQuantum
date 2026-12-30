"""Real torch.distributed execution of rank-owned TN slices."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.compute.local import get_platform_runtime
from flagquantum.runtime.distributed import placement as _placement
from flagquantum.runtime.distributed.scope_state import _resolve_process_group

from ....simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkExpectationPlan,
    TensorNetworkSlicingPlan,
)
from .chain_replay import ChainReplay
from .distributed_optimizer import (
    GRADIENT_REDUCTION_MODES,
    _packed_owner_layout,
    plan_tn_parameter_owners,
)
from .grid_replay import _GridReplay
from .sliced_reverse import execute_sliced_tn_explicit_reverse
from .sliced_tasks import DistributedTNSliceTaskPlan


@dataclass(frozen=True)
class DistributedSlicedTNReverseResult:
    """Rank-local work and globally reduced sliced-TN result."""

    value: torch.Tensor
    parameter_gradients: tuple[torch.Tensor, ...]
    task_plan_identity: str
    rank: int
    world_size: int
    local_world_size: int
    node_count: int
    local_task_count: int
    local_slice_batch_size: int
    local_forward_operation_count: int
    local_reverse_operation_count: int
    local_execution_seconds: float
    collective_seconds: float
    collective_count: int
    collective_payload_bytes_per_rank: int
    nonfinite_cotangent_count: int
    nonfinite_parameter_gradient_count: int
    local_saved_tape_bytes: int
    local_peak_slice_tensor_bytes: int
    local_rematerialized_operation_count: int
    gradient_aggregation_semantics: str
    parameter_gradient_owner_ranks: tuple[int, ...]
    local_cuda_graph_replays: int = 0
    local_real_batches: int = 0
    local_packed_gate_pullbacks: int = 0
    # The trainer consumes this immediately. Preserve the public tuple of
    # views for reverse callers without stacking them again for SGD.
    _scalar_gradients: torch.Tensor | None = field(
        default=None, repr=False, compare=False
    )

    def summary(self) -> dict[str, Any]:
        return {
            "task_plan_identity": self.task_plan_identity,
            "rank": self.rank,
            "world_size": self.world_size,
            "local_world_size": self.local_world_size,
            "node_count": self.node_count,
            "rank_placement": {
                "rank": self.rank,
                "local_rank": self.rank % max(1, self.local_world_size),
                "world_size": self.world_size,
                "local_world_size": self.local_world_size,
                "node_rank": self.rank // max(1, self.local_world_size),
                "node_count": self.node_count,
            },
            "local_task_count": self.local_task_count,
            "local_cuda_graph_replays": self.local_cuda_graph_replays,
            "local_real_batches": self.local_real_batches,
            "local_packed_gate_pullbacks": self.local_packed_gate_pullbacks,
            "local_slice_batch_size": self.local_slice_batch_size,
            "local_slice_batch_count": self.local_task_count
            // self.local_slice_batch_size,
            "local_forward_operation_count": self.local_forward_operation_count,
            "local_reverse_operation_count": self.local_reverse_operation_count,
            "local_execution_seconds": self.local_execution_seconds,
            "collective_seconds": self.collective_seconds,
            "collective_count": self.collective_count,
            "collective_payload_bytes_per_rank": (
                self.collective_payload_bytes_per_rank
            ),
            "nonfinite_cotangent_count": self.nonfinite_cotangent_count,
            "nonfinite_parameter_gradient_count": (
                self.nonfinite_parameter_gradient_count
            ),
            "local_saved_tape_bytes": self.local_saved_tape_bytes,
            "local_peak_slice_tensor_bytes": self.local_peak_slice_tensor_bytes,
            "local_rematerialized_operation_count": (
                self.local_rematerialized_operation_count
            ),
            "distribution_semantics": "sharded_across_ranks",
            "forward_distribution_semantics": "sharded_across_ranks",
            "backward_distribution_semantics": "sharded_across_ranks",
            "gradient_distribution_semantics": (
                "sharded_across_ranks"
                if self.gradient_aggregation_semantics == "reduce_to_parameter_owner"
                else "replicated_after_all_reduce"
            ),
            "local_gradient_contribution_semantics": "rank_owned_slice_contributions",
            "gradient_aggregation_semantics": self.gradient_aggregation_semantics,
            "parameter_gradient_owner_ranks": self.parameter_gradient_owner_ranks,
            "scalability_claim_allowed": False,
            "scalability_blockers": (
                "accelerator_capacity_evidence_pending",
                "production_benchmark_audit_pending",
            ),
        }


def _fill_unused(
    parameters: Sequence[torch.Tensor], gradients: Sequence[torch.Tensor | None]
) -> tuple[torch.Tensor, ...]:
    """Materialize absent scalar gradients in a single zeroed allocation.

    Each slot has independent storage within the vector, including on the
    fallback path where collectives may write gradients in place.
    """
    missing = [p for p, g in zip(parameters, gradients, strict=True) if g is None]
    if len(missing) > 1:
        first = missing[0]
        if first.is_cuda and all(
            p.ndim == 0
            and p.device == first.device
            and p.dtype == first.dtype
            and p.layout == torch.strided
            for p in missing
        ):
            zeros = iter(first.new_zeros(len(missing)).unbind())
            return tuple(next(zeros) if g is None else g for g in gradients)
    return tuple(
        torch.zeros_like(p) if g is None else g
        for p, g in zip(parameters, gradients, strict=True)
    )


def _reduce_scalars(
    value: torch.Tensor,
    gradients: tuple[torch.Tensor, ...] | torch.Tensor,
    owners: tuple[int, ...],
    rank: int,
    process_group: Any,
    *,
    owner_only: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Reduce the scalar expectation and real angles with one collective."""
    dtype = value.real.dtype
    if value.numel() != 1 or dtype not in (torch.float32, torch.float64):
        return None
    # Both complex lanes are reduced, including for non-Hermitian outputs.
    lanes = torch.view_as_real(value.resolve_conj()) if value.is_complex() else value
    parts = lanes.reshape(-1)
    if isinstance(gradients, torch.Tensor):
        if (
            gradients.shape != (len(owners),)
            or not owners
            or gradients.dtype != dtype
            or gradients.device != value.device
            or gradients.layout != torch.strided
        ):
            return None
        packed = torch.cat((parts, gradients))
    else:
        if not gradients or not all(
            g.ndim == 0
            and g.dtype == dtype
            and g.device == value.device
            and g.layout == torch.strided
            for g in gradients
        ):
            return None
        packed = torch.stack((*parts.unbind(), *gradients))
    dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=process_group)
    result = packed[: len(parts)].view_as(lanes)
    reduced = packed[len(parts) :]
    if owner_only:
        # The ownership plan assigns monotonically increasing contiguous ranges.
        start = bisect_left(owners, rank)
        stop = bisect_left(owners, rank + 1)
        if start:
            reduced[:start].zero_()
        if stop < len(owners):
            reduced[stop:].zero_()
    output = torch.view_as_complex(result) if value.is_complex() else result
    return output, reduced


def execute_distributed_sliced_tn_explicit_reverse(
    plan: TensorNetworkContractionPlan | TensorNetworkExpectationPlan,
    slicing: TensorNetworkSlicingPlan,
    tasks: DistributedTNSliceTaskPlan,
    parameters: Sequence[torch.Tensor],
    *,
    process_group: Any | None = None,
    output_cotangent: torch.Tensor | None = None,
    checkpoint_budget_bytes: int | None = None,
    compiled_reverse: bool = False,
    deferred_parameter_pullback: bool = False,
    slice_batch_size: int = 1,
    gradient_reduction: str = "all_reduce",
    _ket_count: int = 0,
    _packed_gradients_only: bool = False,
    _angle_batch: tuple[torch.Tensor, torch.Tensor] | None = None,
    _grid_replay: _GridReplay | None = None,
) -> DistributedSlicedTNReverseResult:
    """Execute only rank-owned slices, then reduce value and all gradients."""

    if not dist.is_initialized():
        raise RuntimeError(
            "distributed sliced TN reverse requires an initialized process group"
        )
    process_group = _resolve_process_group(process_group)
    tasks.validate()
    return _execute_validated_sliced_reverse(
        plan,
        slicing,
        tasks,
        parameters,
        process_group=process_group,
        output_cotangent=output_cotangent,
        checkpoint_budget_bytes=checkpoint_budget_bytes,
        compiled_reverse=compiled_reverse,
        deferred_parameter_pullback=deferred_parameter_pullback,
        slice_batch_size=slice_batch_size,
        gradient_reduction=gradient_reduction,
        _ket_count=_ket_count,
        _packed_gradients_only=_packed_gradients_only,
        _angle_batch=_angle_batch,
        _grid_replay=_grid_replay,
    )


def _execute_validated_sliced_reverse(
    plan: TensorNetworkContractionPlan | TensorNetworkExpectationPlan | None,
    slicing: TensorNetworkSlicingPlan | None,
    tasks: DistributedTNSliceTaskPlan | None,
    parameters: Sequence[torch.Tensor],
    *,
    process_group: Any | None,
    output_cotangent: torch.Tensor | None = None,
    checkpoint_budget_bytes: int | None = None,
    compiled_reverse: bool = False,
    deferred_parameter_pullback: bool = False,
    slice_batch_size: int = 1,
    gradient_reduction: str = "all_reduce",
    _ket_count: int = 0,
    _packed_gradients_only: bool = False,
    _angle_batch: tuple[torch.Tensor, torch.Tensor] | None = None,
    _grid_replay: _GridReplay | None = None,
    _chain_replay: ChainReplay | None = None,
) -> DistributedSlicedTNReverseResult:
    """Reuse a validated task plan while checking live placement on each step."""
    world_size = int(dist.get_world_size(group=process_group))
    rank = int(dist.get_rank(group=process_group))
    if gradient_reduction not in GRADIENT_REDUCTION_MODES:
        raise ValueError(
            f"gradient_reduction must be one of {sorted(GRADIENT_REDUCTION_MODES)}"
        )
    if _chain_replay is not None:
        interval = _chain_replay.interval
        local_world_size = _placement.resolve_local_world_size(world_size)
        if (
            interval.world != world_size
            or interval.rank != rank
            or interval.local_world_size != local_world_size
            or (local_world_size != world_size and world_size != 2)
            or _chain_replay.group is not process_group
        ):
            raise RuntimeError("TN interval placement does not match the process group")
        node_count = _placement.resolve_node_count(world_size, local_world_size)
        identity = interval.identity
        local_count = 1
    else:
        if tasks is None or plan is None or slicing is None:
            raise ValueError("a sliced reverse requires a complete slice plan")
        if tasks.world_size != world_size:
            raise RuntimeError(
                "TN slice task plan world size does not match process group"
            )
        # The task plan decides which node owns each slice, so a plan built from a
        # different placement than the one this process group runs on would place
        # slices on hosts that do not exist. Fail closed instead of reporting a
        # topology the collective never used.
        if tasks.local_world_size != _placement.resolve_local_world_size(world_size):
            raise RuntimeError(
                "TN slice task plan local world size does not match the process "
                f"group placement: plan={tasks.local_world_size} "
                f"placement={_placement.resolve_local_world_size(world_size)}"
            )
        if (
            tasks.slicing_labels != slicing.sliced_labels
            or tasks.slice_shape != slicing.slice_shape
        ):
            raise ValueError("TN slice task plan does not match the slicing plan")
        local_tasks = tuple(task for task in tasks.tasks if task.owner_rank == rank)
        if not local_tasks:
            raise RuntimeError(
                "distributed sliced TN reverse requires at least one task per rank"
            )

        local_world_size = tasks.local_world_size
        node_count = tasks.node_count
        identity = tasks.identity
        local_count = len(local_tasks)
    cuda_parameter = next(
        (parameter for parameter in parameters if parameter.is_cuda), None
    )
    packed_grid = _grid_replay is not None and _angle_batch is not None
    if cuda_parameter is not None and _chain_replay is None and not packed_grid:
        get_platform_runtime("cuda").synchronize(cuda_parameter.device)
    local_start = perf_counter()
    local = None
    if _chain_replay is not None:
        if _angle_batch is None:
            raise RuntimeError("chain transfer requires packed rotation angles")
        local = _chain_replay.run(_angle_batch[0])
    elif _grid_replay is not None and _angle_batch is not None:
        angles = _angle_batch[0]
        local = _grid_replay.run(angles)
        if local is None:
            # The original plan supplied only structural data for replay.
            # Rebuild fresh gates before falling back to ordinary execution.
            cone = _grid_replay.cone
            plan, _ket_count = _grid_replay.grid.bind(cone.program, cone.device, angles)
    if local is None:
        if plan is None or slicing is None or _chain_replay is not None:
            raise RuntimeError("missing local TN transfer result")
        local = execute_sliced_tn_explicit_reverse(
            plan,
            slicing,
            parameters if _angle_batch is None else (_angle_batch[0],),
            output_cotangent=output_cotangent,
            checkpoint_budget_bytes=checkpoint_budget_bytes,
            compiled_reverse=compiled_reverse,
            deferred_parameter_pullback=deferred_parameter_pullback,
            slice_batch_size=slice_batch_size,
            _ket_count=_ket_count,
            _task_assignments=tuple(task.assignments for task in local_tasks),
        )
    # Successful replays already read the local diagnostics on the host.
    # Include the gradient index copy in collective packing so it can
    # flow into the reduction without a device-wide barrier.
    replayed = _chain_replay is not None or (
        packed_grid and local.cuda_graph_replays > 0
    )
    collective_start = perf_counter() if replayed else 0.0
    vector = local._scalar_gradients
    nonfinite = local.nonfinite_parameter_gradient_count
    if _angle_batch is not None:
        # Restore optimizer order before reduction. A rotation outside
        # the observable support has a zero gradient on every rank.
        angles, indices = _angle_batch
        vector = angles.new_zeros(len(parameters))
        (gradient,) = local.parameter_gradients
        if gradient is not None:
            vector.index_copy_(0, indices, gradient)
            if nonfinite and _chain_replay is None:
                nonfinite = int((~torch.isfinite(gradient)).sum().item())
    gradients = (
        _fill_unused(parameters, local.parameter_gradients) if vector is None else ()
    )
    if not replayed:
        if local.value.is_cuda:
            get_platform_runtime("cuda").synchronize(local.value.device)
        collective_start = perf_counter()
    local_seconds = collective_start - local_start
    gradient_owners = (
        plan_tn_parameter_owners(len(parameters), world_size) if parameters else ()
    )
    # Packing creates independent storage. Only the in-place fallback
    # needs a private copy of the rank-local objective.
    scalars = _reduce_scalars(
        local.value,
        gradients if vector is None else vector,
        gradient_owners,
        rank,
        process_group,
        owner_only=gradient_reduction == "owner_reduce",
    )
    scalar_gradients = None
    if scalars is not None:
        value, scalar_gradients = scalars
        # The trainer passes the vector directly to SGD. Avoid creating a
        # Python tensor view per parameter just to discard the whole tuple.
        gradients = () if _packed_gradients_only else scalar_gradients.unbind()
        gradient_collective_count = 0
    else:
        if _angle_batch is not None:
            raise RuntimeError("expected a scalar reduction for batched grid angles")
        if vector is not None:
            gradients = _fill_unused(parameters, local.parameter_gradients)
        value = local.value.clone()
        dist.all_reduce(value, op=dist.ReduceOp.SUM, group=process_group)
        if gradient_reduction == "all_reduce":
            for gradient in gradients:
                dist.all_reduce(gradient, op=dist.ReduceOp.SUM, group=process_group)
            gradient_collective_count = len(gradients)
        elif gradients:
            reference = gradients[0]
            if any(
                item.device != reference.device or item.dtype != reference.dtype
                for item in gradients
            ):
                raise ValueError(
                    "packed owner gradient reduction requires one dtype and device"
                )
            chunk_size, offsets = _packed_owner_layout(
                gradients, gradient_owners, world_size
            )
            packed = torch.zeros(
                world_size * chunk_size,
                dtype=reference.dtype,
                device=reference.device,
            )
            for index, (gradient, owner) in enumerate(
                zip(gradients, gradient_owners, strict=True)
            ):
                start = owner * chunk_size + offsets[index]
                packed[start : start + gradient.numel()].copy_(gradient.reshape(-1))
            # One packed all-reduce is supported consistently by both the NCCL
            # production path and the Gloo semantic-test path.  Only owner chunks
            # are materialized back into gradient tensors below.
            dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=process_group)
            owned_chunk = packed[rank * chunk_size : (rank + 1) * chunk_size]
            for index, (gradient, owner) in enumerate(
                zip(gradients, gradient_owners, strict=True)
            ):
                if owner == rank:
                    start = offsets[index]
                    gradient.copy_(
                        owned_chunk[start : start + gradient.numel()].view_as(gradient)
                    )
                else:
                    gradient.zero_()
            gradient_collective_count = 1
        else:
            gradient_collective_count = 0
    if value.is_cuda:
        get_platform_runtime("cuda").synchronize(value.device)
    collective_seconds = perf_counter() - collective_start
    payload_bytes = value.numel() * value.element_size()
    if scalar_gradients is not None:
        payload_bytes += scalar_gradients.numel() * scalar_gradients.element_size()
    else:
        payload_bytes += sum(
            gradient.numel() * gradient.element_size() for gradient in gradients
        )
    stages = _grid_replay.stages if _grid_replay is not None else None
    segments = (stages or _grid_replay.branches) if _grid_replay else None
    if _chain_replay is not None:
        exchange = _chain_replay.seconds()
        local_seconds -= exchange
        collective_seconds += exchange
        additional_collectives = gradient_collective_count + 1
        payload_bytes += _chain_replay.payload_bytes
    elif segments is not None:
        stage_seconds = segments.seconds()
        local_seconds -= stage_seconds
        collective_seconds += stage_seconds
        additional_collectives = gradient_collective_count + len(segments.events)
        payload_bytes += sum(t.nbytes for t in segments.graphs.boundaries)
    else:
        additional_collectives = gradient_collective_count
    return DistributedSlicedTNReverseResult(
        value=value,
        parameter_gradients=gradients,
        _scalar_gradients=scalar_gradients,
        task_plan_identity=stages.identity if stages else identity,
        rank=rank,
        world_size=world_size,
        local_world_size=local_world_size,
        node_count=node_count,
        local_task_count=stages.cuts.local_rows if stages else local_count,
        local_cuda_graph_replays=local.cuda_graph_replays,
        local_real_batches=local.real_batches,
        local_packed_gate_pullbacks=local.packed_gate_pullbacks,
        local_slice_batch_size=(
            stages.cuts.local_rows if stages else int(slice_batch_size)
        ),
        local_forward_operation_count=local.forward_operation_count,
        local_reverse_operation_count=local.reverse_operation_count,
        local_execution_seconds=local_seconds,
        collective_seconds=collective_seconds,
        collective_count=1 + additional_collectives,
        collective_payload_bytes_per_rank=payload_bytes,
        nonfinite_cotangent_count=local.nonfinite_cotangent_count,
        nonfinite_parameter_gradient_count=nonfinite,
        local_saved_tape_bytes=local.saved_tape_bytes,
        local_peak_slice_tensor_bytes=local.peak_slice_tensor_bytes,
        local_rematerialized_operation_count=(local.rematerialized_operation_count),
        gradient_aggregation_semantics=(
            "reduce_to_parameter_owner"
            if gradient_reduction == "owner_reduce"
            else "all_reduce_replicated_result"
        ),
        parameter_gradient_owner_ranks=gradient_owners,
    )
