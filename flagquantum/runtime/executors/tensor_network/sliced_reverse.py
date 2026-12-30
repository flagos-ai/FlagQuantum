"""Single-device sliced forward and explicit reverse contraction."""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from itertools import product
from math import prod

import torch

from ....simulation.tensor_network.contraction import (
    _canonicalize_unit_extent_nodes,
    _slice_nodes,
)
from ....simulation.tensor_network.models import (
    PairContractionStep,
    TensorNetworkContractionPlan,
    TensorNetworkExpectationPlan,
    TensorNetworkNode,
    TensorNetworkSlicingPlan,
)
from ....simulation.tensor_network.path_search import _label_dims
from ....simulation.tensor_network.stages import kahan_add
from .checkpointing import (
    execute_checkpointed_tn_reverse_dag,
    execute_tn_forward_with_checkpoint_tape,
    plan_tn_checkpoints,
)
from .compiled_execution import (
    _execute_validated_compiled_reverse,
    _execute_validated_forward,
)
from .distributed_dag import (
    DistributedTNContractionDAG,
    plan_distributed_tn_contraction_dag,
)
from .finite_checks import _count_nonfinite_tensors
from .joint_planning import (
    _predict_rematerialization_peak,
    _predict_reverse_cotangent_peak,
)
from .reverse_dag import (
    DistributedTNReverseDAG,
    _execute_validated_reverse,
    _plan_validated_reverse,
)
from .slice_replay import (
    _PACKED_TAPE_LIMIT,
    _replay_chunked_slices,
    _replay_local_slices,
    _replay_slice,
    _ReplayLayout,
)
from .training_cuts import _training_layout, _TrainingLayout


@dataclass(frozen=True)
class SlicedTNExplicitReverseResult:
    """Auditable result of local sliced forward, reverse, and pullback."""

    value: torch.Tensor
    parameter_gradients: tuple[torch.Tensor | None, ...]
    slice_count: int
    forward_operation_count: int
    reverse_operation_count: int
    nonfinite_cotangent_count: int
    nonfinite_parameter_gradient_count: int
    saved_tape_bytes: int
    rematerialized_operation_count: int
    peak_slice_tensor_bytes: int = 0
    reduction_method: str = "kahan_compensated"
    execution_semantics: str = "single_device_sliced_reverse"
    scalability_claim_allowed: bool = False
    cuda_graph_replays: int = 0
    real_batches: int = 0
    packed_gate_pullbacks: int = 0
    _scalar_gradients: torch.Tensor | None = field(
        default=None, repr=False, compare=False
    )

    def summary(self) -> dict[str, object]:
        return {
            "slice_count": self.slice_count,
            "cuda_graph_replays": self.cuda_graph_replays,
            "real_batches": self.real_batches,
            "packed_gate_pullbacks": self.packed_gate_pullbacks,
            "forward_operation_count": self.forward_operation_count,
            "reverse_operation_count": self.reverse_operation_count,
            "nonfinite_cotangent_count": self.nonfinite_cotangent_count,
            "nonfinite_parameter_gradient_count": (
                self.nonfinite_parameter_gradient_count
            ),
            "saved_tape_bytes": self.saved_tape_bytes,
            "peak_slice_tensor_bytes": self.peak_slice_tensor_bytes,
            "rematerialized_operation_count": (self.rematerialized_operation_count),
            "reduction_method": self.reduction_method,
            "execution_semantics": self.execution_semantics,
            "scalability_claim_allowed": self.scalability_claim_allowed,
        }


@dataclass(frozen=True)
class SlicedTNCheckpointMemoryPlan:
    """Conservative one-slice checkpoint/reverse working-set estimate."""

    checkpoint_budget_bytes: int
    checkpoint_value_ids: tuple[str, ...]
    saved_checkpoint_bytes: int
    logical_forward_peak_bytes: int
    forward_peak_bytes: int
    forward_workspace_multiplier: int
    raw_input_bytes: int
    reverse_cotangent_peak_bytes: int
    rematerialization_peak_bytes: int
    predicted_working_set_bytes: int

    def summary(self, *, include_value_ids: bool = True) -> dict[str, object]:
        summary: dict[str, object] = {
            "checkpoint_budget_bytes": self.checkpoint_budget_bytes,
            "checkpoint_count": len(self.checkpoint_value_ids),
            "saved_checkpoint_bytes": self.saved_checkpoint_bytes,
            "logical_forward_peak_bytes": self.logical_forward_peak_bytes,
            "forward_peak_bytes": self.forward_peak_bytes,
            "forward_workspace_multiplier": self.forward_workspace_multiplier,
            "raw_input_bytes": self.raw_input_bytes,
            "reverse_cotangent_peak_bytes": (self.reverse_cotangent_peak_bytes),
            "rematerialization_peak_bytes": self.rematerialization_peak_bytes,
            "predicted_working_set_bytes": self.predicted_working_set_bytes,
        }
        if include_value_ids:
            summary["checkpoint_value_ids"] = self.checkpoint_value_ids
        return summary


def _slice_objective(slicing: TensorNetworkSlicingPlan) -> str:
    if (
        slicing.contraction_path
        and slicing.contraction_path_source != "native_training"
    ):
        return "external_cotengra"
    return "quality_multistart"


def _sliced_tn_dag(
    plan: TensorNetworkContractionPlan | TensorNetworkExpectationPlan,
    slicing: TensorNetworkSlicingPlan,
    assignments: Sequence[tuple[int, int]] | None,
) -> DistributedTNContractionDAG:
    if not slicing.budget_satisfied:
        raise ValueError("cannot plan tape for an unsatisfied slicing plan")
    source_nodes = plan.nodes
    source_outputs = plan.output_labels
    if slicing.canonicalize_unit_extent_labels:
        source_nodes, source_outputs = _canonicalize_unit_extent_nodes(
            source_nodes, source_outputs
        )
    dims = _label_dims(source_nodes)
    selected = (
        tuple((int(label), int(value)) for label, value in assignments)
        if assignments is not None
        else tuple((label, 0) for label in slicing.sliced_labels)
    )
    if tuple(label for label, _ in selected) != slicing.sliced_labels:
        raise ValueError("TN tape estimate assignments do not match slicing labels")
    if any(value < 0 or value >= dims[label] for label, value in selected):
        raise ValueError("TN tape estimate assignment is outside the label extent")
    subnodes = _slice_nodes(source_nodes, dict(selected))
    subplan = replace(plan, nodes=subnodes, output_labels=source_outputs, path=())
    return plan_distributed_tn_contraction_dag(
        subplan,
        world_size=1,
        objective=_slice_objective(slicing),
        small_tensor_replication_bytes=1 << 62,
        pair_steps=slicing.contraction_path or None,
    )


def estimate_sliced_tn_full_tape_bytes(
    plan: TensorNetworkContractionPlan | TensorNetworkExpectationPlan,
    slicing: TensorNetworkSlicingPlan,
    *,
    assignments: Sequence[tuple[int, int]] | None = None,
) -> int:
    """Estimate bytes retained by the current full-tape reverse for one slice."""

    if not slicing.budget_satisfied:
        raise ValueError("cannot estimate tape for an unsatisfied slicing plan")
    dag = _sliced_tn_dag(plan, slicing, assignments)
    return sum(value.nbytes for value in dag.values)


def plan_sliced_tn_checkpoint_memory(
    plan: TensorNetworkContractionPlan | TensorNetworkExpectationPlan,
    slicing: TensorNetworkSlicingPlan,
    *,
    checkpoint_budget_bytes: int,
    assignments: Sequence[tuple[int, int]] | None = None,
) -> SlicedTNCheckpointMemoryPlan:
    """Plan a conservative complete reverse working set for one slice."""

    if checkpoint_budget_bytes < 0:
        raise ValueError("sliced TN checkpoint budget must be non-negative")
    dag = _sliced_tn_dag(plan, slicing, assignments)
    checkpoints = plan_tn_checkpoints(
        dag,
        budget_bytes=checkpoint_budget_bytes,
    )
    local_bytes = {value.value_id: value.nbytes for value in dag.values}
    raw_input_bytes = sum(
        value.nbytes for value in dag.values if value.producer_id is None
    )
    cotangent_peak = _predict_reverse_cotangent_peak(dag, local_bytes)
    rematerialization_peak = _predict_rematerialization_peak(
        dag,
        local_bytes,
        checkpoints.checkpoint_value_ids,
    )
    reverse_peak = (
        raw_input_bytes
        + checkpoints.saved_intermediate_bytes
        + cotangent_peak
        + rematerialization_peak
    )
    logical_forward_peak = _predict_checkpoint_forward_peak(
        dag,
        local_bytes,
        checkpoints.checkpoint_value_ids,
    )
    forward_workspace_multiplier = 2
    forward_peak = logical_forward_peak * forward_workspace_multiplier
    predicted = max(forward_peak, reverse_peak)
    return SlicedTNCheckpointMemoryPlan(
        checkpoint_budget_bytes=checkpoint_budget_bytes,
        checkpoint_value_ids=checkpoints.checkpoint_value_ids,
        saved_checkpoint_bytes=checkpoints.saved_intermediate_bytes,
        logical_forward_peak_bytes=logical_forward_peak,
        forward_peak_bytes=forward_peak,
        forward_workspace_multiplier=forward_workspace_multiplier,
        raw_input_bytes=raw_input_bytes,
        reverse_cotangent_peak_bytes=cotangent_peak,
        rematerialization_peak_bytes=rematerialization_peak,
        predicted_working_set_bytes=predicted,
    )


def _predict_checkpoint_forward_peak(
    dag: DistributedTNContractionDAG,
    local_bytes: dict[str, int],
    checkpoint_value_ids: tuple[str, ...],
) -> int:
    """Simulate allocation-before-release in the streaming checkpoint forward."""

    retained = {value.value_id for value in dag.values if value.producer_id is None}
    retained.update(checkpoint_value_ids)
    retained.add(dag.output_value_id)
    remaining_uses = {value.value_id: 0 for value in dag.values}
    for operation in dag.operations:
        for value_id in operation.input_value_ids:
            remaining_uses[value_id] += 1
    live = {value.value_id for value in dag.values if value.producer_id is None}
    peak = sum(local_bytes[value_id] for value_id in live)
    for operation in dag.operations:
        live.add(operation.output_value_id)
        peak = max(peak, sum(local_bytes[value_id] for value_id in live))
        for value_id in operation.input_value_ids:
            remaining_uses[value_id] -= 1
            if remaining_uses[value_id] == 0 and value_id not in retained:
                live.remove(value_id)
    return peak


@dataclass(frozen=True)
class _SliceSchedule:
    objective: str
    batch_size: int
    inputs: tuple[tuple[str, tuple[int, ...], torch.Size, torch.dtype], ...]
    outputs: tuple[int, ...]
    path: tuple[PairContractionStep, ...] | None
    dag: DistributedTNContractionDAG
    reverse: DistributedTNReverseDAG
    layout: _ReplayLayout
    source: _TrainingLayout | None = None
    cuts: tuple[int, ...] = ()
    compact: _SliceSchedule | None = None
    single_grid: bool = False

    def matches_source(
        self,
        nodes: Sequence[TensorNetworkNode],
        layout: _TrainingLayout,
        cuts: tuple[int, ...],
    ) -> bool:
        # The layout checks every label and extent. Selecting a cut leaves
        # node names and dtypes unchanged, so compare those against the DAG
        # inputs without constructing sliced views.
        return (
            self.source is layout
            and self.cuts == cuts
            and all(
                node.name == name and node.tensor.dtype == dtype
                for node, (name, _, _, dtype) in zip(nodes, self.inputs, strict=True)
            )
        )


# Keep only the last validated structure per context. The input tensors,
# autograd graph, assignments, checkpoints and tapes belong to each call.
_last_schedule: ContextVar[_SliceSchedule | None] = ContextVar(
    "tn_slice_schedule", default=None
)


def _compact_grid_axes(
    path: tuple[PairContractionStep, ...],
) -> bool:
    """Amortize a second schedule only on long, small-product trees."""
    return (
        len(path) >= 1024
        and max(step.intermediate_size for step in path) <= 1 << 22
        and sum(1 in step.output_shape for step in path) >= len(path) // 4
    )


def _slice_schedule(
    plan: TensorNetworkContractionPlan | TensorNetworkExpectationPlan,
    path: tuple[PairContractionStep, ...] | None,
    batch_size: int,
    objective: str,
    *,
    single_grid: bool = False,
) -> _SliceSchedule:
    """Reuse the immutable DAGs for identical sliced layouts and pair paths."""
    inputs = tuple(
        (node.name, node.labels, node.tensor.shape, node.tensor.dtype)
        for node in plan.nodes
    )
    cached = _last_schedule.get()
    if (
        cached is not None
        and cached.single_grid == single_grid
        and cached.objective == objective
        and cached.batch_size == batch_size
        and cached.inputs == inputs
        and cached.outputs == plan.output_labels
        and cached.path == path
    ):
        return cached
    pair_steps = path
    if batch_size > 1:
        # The leading axis indexes independent replicas. Searching with this
        # shared label makes every pair look connected. Search a single slice
        # and carry the batch label through each contraction instead.
        batch_label = plan.output_labels[0]
        if pair_steps is None:
            member = replace(
                plan,
                nodes=tuple(
                    replace(node, tensor=node.tensor[0], labels=node.labels[1:])
                    for node in plan.nodes
                ),
                output_labels=plan.output_labels[1:],
            )
            pair_steps = member.quality_multistart_path()
        pair_steps = tuple(
            replace(
                step,
                left_labels=(batch_label, *step.left_labels),
                right_labels=(batch_label, *step.right_labels),
                output_labels=(batch_label, *step.output_labels),
                output_shape=(batch_size, *step.output_shape),
                estimated_cost=batch_size * step.estimated_cost,
                intermediate_size=batch_size * step.intermediate_size,
            )
            for step in pair_steps
        )
    dag = plan_distributed_tn_contraction_dag(
        plan,
        world_size=1,
        objective=objective,
        small_tensor_replication_bytes=1 << 62,
        pair_steps=pair_steps,
    )
    # The forward planner validates its result before returning it.
    reverse = _plan_validated_reverse(dag)
    schedule = _SliceSchedule(
        objective,
        batch_size,
        inputs,
        plan.output_labels,
        path,
        dag,
        reverse,
        _ReplayLayout.from_dag(dag),
        single_grid=single_grid,
    )
    # Independent grid slices often have the same products with different
    # placements of singleton axes. Removing those axes lets the forward
    # and reverse schedules batch them together. Only packed replay can
    # consume a flat scalar in place of the public singleton output.
    flatten = bool(
        batch_size == 1
        and path
        and single_grid
        and plan.nodes[0].tensor.dtype == torch.complex128
        and any(node.name.endswith(":crossing") for node in plan.nodes)
        and _compact_grid_axes(path)
    )
    if (
        batch_size == 1
        and path
        and (flatten or any(len(step.output_shape) > 25 for step in path))
        and all(sum(d > 1 for d in step.output_shape) <= 26 for step in path)
    ):
        # Packed replay flattens leaves and cotangents. When 25 or 26 non-unit
        # axes are live even the singleton output axis has to go. Restore
        # the public shape after replay, without permuting any elements.
        # Keep the original schedule for eager and checkpointed execution.
        units = {k for k, d in _label_dims(plan.nodes).items() if d == 1}
        if not flatten and all(
            sum(d > 1 for d in step.output_shape) <= 24 for step in path
        ):
            units.difference_update(plan.output_labels)
        if units:

            def keep(labels: tuple[int, ...]) -> tuple[int, ...]:
                return tuple(k for k in labels if k not in units)

            nodes = tuple(
                replace(
                    node,
                    labels=keep(node.labels),
                    tensor=node.tensor.reshape(
                        tuple(
                            d
                            for k, d in zip(node.labels, node.tensor.shape, strict=True)
                            if k not in units
                        )
                    ),
                )
                for node in plan.nodes
            )
            compact_path = tuple(
                replace(
                    step,
                    left_labels=keep(step.left_labels),
                    right_labels=keep(step.right_labels),
                    output_labels=keep(step.output_labels),
                    output_shape=tuple(
                        d
                        for k, d in zip(
                            step.output_labels, step.output_shape, strict=True
                        )
                        if k not in units
                    ),
                )
                for step in path
            )
            compact = _slice_schedule(
                replace(
                    plan, nodes=nodes, path=(), output_labels=keep(plan.output_labels)
                ),
                compact_path,
                1,
                objective,
            )
            schedule = replace(schedule, compact=compact)
    _last_schedule.set(schedule)
    return schedule


def _real_cpu_inputs(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
    """Check every fresh CPU operand before dropping imaginary zero lanes."""
    dtype = inputs["input:0"].dtype
    if (
        (dtype == torch.complex64 and torch.get_float32_matmul_precision() != "highest")
        or any(t.dtype != dtype for t in inputs.values())
        or sum(t.numel() for t in inputs.values()) > 65536
    ):
        return None
    flat = torch.cat([t.reshape(-1) for t in inputs.values()])
    if torch.count_nonzero(flat.imag) or not torch.isfinite(flat.real).all():
        return None
    return {key: t.real for key, t in inputs.items()}


def _gate_pullback(
    nodes: Sequence[torch.Tensor],
    parameters: Sequence[torch.Tensor],
    cotangents: Sequence[torch.Tensor],
    *,
    use_cpu_pair: bool,
) -> tuple[torch.Tensor | None, ...]:
    """For small CPU gates, seed the VJP with a single real inner product.

    The gradient of Re(sum(conj(cotangent) * gate)) with respect to each
    gate is its original cotangent. Treat the seeds as constants. One
    implicit scalar seed avoids per-output symbolic shape validation.
    """
    first = nodes[0]
    if (
        use_cpu_pair
        and torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cpu")
        and sum(node.numel() for node in nodes) <= 65536
        and all(
            node.device == seed.device == first.device
            and node.dtype == seed.dtype == first.dtype
            and node.layout == seed.layout == torch.strided
            and node.shape == seed.shape
            for node, seed in zip(nodes, cotangents, strict=True)
        )
    ):
        gates = torch.cat([node.reshape(-1) for node in nodes])
        seeds = torch.cat([seed.detach().reshape(-1) for seed in cotangents])
        loss = torch.vdot(seeds, gates).real
        return torch.autograd.grad(
            loss, parameters, allow_unused=True, retain_graph=True
        )
    return torch.autograd.grad(
        tuple(nodes),
        parameters,
        grad_outputs=tuple(cotangents),
        allow_unused=True,
        retain_graph=True,
    )


def execute_sliced_tn_explicit_reverse(
    plan: TensorNetworkContractionPlan | TensorNetworkExpectationPlan,
    slicing: TensorNetworkSlicingPlan,
    parameters: Sequence[torch.Tensor],
    *,
    output_cotangent: torch.Tensor | None = None,
    checkpoint_budget_bytes: int | None = None,
    compiled_reverse: bool = False,
    deferred_parameter_pullback: bool = False,
    slice_batch_size: int = 1,
    _ket_count: int = 0,
    _task_assignments: Sequence[Sequence[tuple[int, int]]] | None = None,
) -> SlicedTNExplicitReverseResult:
    """Run every slice through the existing explicit DAG reverse path.

    This is a single-device development path. Each slice obtains all requested
    parameter gradients in one pullback; contraction is never repeated once per
    parameter.
    """

    if not slicing.budget_satisfied:
        raise ValueError("cannot execute a slicing plan with an unsatisfied budget")
    parameters = tuple(parameters)
    if any(not parameter.requires_grad for parameter in parameters):
        raise ValueError("all sliced TN pullback parameters must require gradients")
    if checkpoint_budget_bytes is not None and checkpoint_budget_bytes < 0:
        raise ValueError("sliced TN checkpoint budget must be non-negative")
    batch_size = int(slice_batch_size)
    if batch_size <= 0:
        raise ValueError("slice_batch_size must be positive")
    if deferred_parameter_pullback and batch_size != 1:
        raise ValueError("deferred parameter pullback does not support slice batching")
    source_nodes = plan.nodes
    source_outputs = plan.output_labels
    if slicing.canonicalize_unit_extent_labels:
        source_nodes, source_outputs = _canonicalize_unit_extent_nodes(
            source_nodes, source_outputs
        )
    layout = (
        _training_layout(source_nodes)
        if slicing.contraction_path_source == "native_training"
        else None
    )
    dims = layout.dims if layout is not None else _label_dims(source_nodes)
    expected_shape = tuple(dims[label] for label in slicing.sliced_labels)
    if expected_shape != slicing.slice_shape:
        raise ValueError("slicing plan shape does not match the tensor network")
    expected_slices = prod(expected_shape) if expected_shape else 1
    if expected_slices != slicing.n_slices:
        raise ValueError("slicing plan count does not match its slice shape")

    value_total: torch.Tensor | None = None
    value_compensation: torch.Tensor | None = None
    gradient_totals: list[torch.Tensor | None] = [None] * len(parameters)
    gradient_compensations: list[torch.Tensor | None] = [None] * len(parameters)
    deferred_node_totals: list[torch.Tensor | None] = [None] * len(source_nodes)
    deferred_node_compensations: list[torch.Tensor | None] = [None] * len(source_nodes)
    forward_operations = 0
    reverse_operations = 0
    nonfinite_cotangents = 0
    saved_tape_bytes = 0
    rematerialized_operations = 0

    if _task_assignments is None:
        value_ranges = [range(dims[label]) for label in slicing.sliced_labels]
        assignment_records = tuple(
            tuple(zip(slicing.sliced_labels, values, strict=True))
            for values in (product(*value_ranges) if value_ranges else ((),))
        )
    else:
        assignment_records = tuple(
            tuple((int(label), int(value)) for label, value in assignments)
            for assignments in _task_assignments
        )
    if len(assignment_records) % batch_size:
        raise ValueError("slice_batch_size must divide the local slice count")
    assignment_batches = tuple(
        assignment_records[index : index + batch_size]
        for index in range(0, len(assignment_records), batch_size)
    )
    batch_label = (
        layout.batch_label if layout is not None else max(dims, default=-1) + 1
    )

    def sliced_batch(
        records: Sequence[Sequence[tuple[int, int]]],
    ) -> tuple[TensorNetworkNode, ...]:
        if (
            len(records) > 1
            and slicing.contraction_path_source == "native_training"
            and source_nodes[0].tensor.device.type == "cpu"
        ):
            # The projected path cuts few bonds. Share every untouched gate
            # through a batch view and materialize only the selected operands.
            cuts = set(slicing.sliced_labels)
            batched = []
            for node in source_nodes:
                if cuts.isdisjoint(node.labels):
                    tensor = node.tensor.expand(len(records), *node.tensor.shape)
                    labels = node.labels
                else:
                    selected = [
                        _slice_nodes((node,), dict(record))[0] for record in records
                    ]
                    tensor = torch.stack([n.tensor for n in selected])
                    labels = selected[0].labels
                batched.append(
                    TensorNetworkNode(
                        tensor=tensor,
                        labels=(batch_label, *labels),
                        name=node.name,
                        metadata=node.metadata,
                    )
                )
            return tuple(batched)
        members = tuple(_slice_nodes(source_nodes, dict(record)) for record in records)
        if len(members) == 1:
            return members[0]
        return tuple(
            TensorNetworkNode(
                tensor=torch.stack(tuple(member[index].tensor for member in members)),
                labels=(batch_label, *members[0][index].labels),
                name=members[0][index].name,
                metadata=members[0][index].metadata,
            )
            for index in range(len(source_nodes))
        )

    # In a single-slice batch the source descriptors and the cut axes
    # determine every sliced input descriptor. The assigned values affect
    # only the data, which replay packs directly from the current nodes.
    source = (
        layout
        if batch_size == 1
        and all(
            tuple(k for k, _ in row) == slicing.sliced_labels
            for row in assignment_records
        )
        else None
    )
    pair_steps = slicing.contraction_path or None
    objective = _slice_objective(slicing)
    single_grid = (
        _task_assignments is not None
        and batch_size == 1
        and len(assignment_batches) == 1
        and source_nodes[0].tensor.is_cuda
        and slicing.contraction_path_source == "native_training"
        and not compiled_reverse
        and checkpoint_budget_bytes is None
        and not torch.are_deterministic_algorithms_enabled()
    )
    schedule = _last_schedule.get()
    template_subnodes = None
    if (
        source is None
        or schedule is None
        or schedule.single_grid != single_grid
        or not schedule.matches_source(source_nodes, source, slicing.sliced_labels)
        or schedule.outputs != source_outputs
        or schedule.path != pair_steps
        or schedule.objective != objective
    ):
        template_subnodes = sliced_batch(assignment_batches[0])
        template_plan = replace(
            plan,
            nodes=template_subnodes,
            output_labels=(
                source_outputs if batch_size == 1 else (batch_label, *source_outputs)
            ),
            path=(),
        )
        schedule = _slice_schedule(
            template_plan, pair_steps, batch_size, objective, single_grid=single_grid
        )
        if source is not None:
            schedule = replace(
                schedule, source=source, cuts=tuple(slicing.sliced_labels)
            )
            _last_schedule.set(schedule)
    dag, reverse = schedule.dag, schedule.reverse
    full_tape_bytes = schedule.layout.tape_bytes
    checkpoints = (
        None
        if checkpoint_budget_bytes is None or full_tape_bytes <= checkpoint_budget_bytes
        else plan_tn_checkpoints(
            dag,
            budget_bytes=checkpoint_budget_bytes,
        )
    )
    # Gate tensors share the same parameter graph across local slices.
    # Retain only small leaf seeds until one joint VJP. Each CUDA replay
    # returns a fresh packed result, so include all its leaves in the bound.
    chunked = len(assignment_batches) in (32, 64, 128, 256)
    packed_candidate = (
        _task_assignments is not None
        and slicing.contraction_path_source == "native_training"
        and batch_size == 1
        and (
            1 <= len(assignment_batches) <= 8
            or len(assignment_batches) == 16
            or chunked
        )
        and not deferred_parameter_pullback
        and checkpoint_budget_bytes is None
        and output_cotangent is None
        and not torch.are_deterministic_algorithms_enabled()
        and min(16, len(assignment_batches)) * schedule.layout.elements <= 262144
    )
    # One slice can use packed CUDA replay too. Keep the original
    # per-slice fallback if graph capture is unavailable.
    joint_pullback = packed_candidate and 1 < len(assignment_batches) <= 4
    if (
        packed_candidate
        and not compiled_reverse
        and source_nodes[0].tensor.is_cuda
        and (len(assignment_batches) <= 4 or full_tape_bytes > _PACKED_TAPE_LIMIT)
    ):
        packed_schedule = schedule.compact or schedule
        run = _replay_chunked_slices if chunked else _replay_local_slices
        packed_replay = run(
            packed_schedule.dag,
            packed_schedule.reverse,
            source_nodes,
            packed_schedule.layout,
            assignment_records,
            parameters,
            ket_count=_ket_count if source_nodes is plan.nodes else 0,
        )
        if packed_replay is not None:
            value, gradients, nonfinite, bad_gradients, real, width, vector = (
                packed_replay
            )
            count = len(assignment_records)
            return SlicedTNExplicitReverseResult(
                value=value.reshape(schedule.dag.values[-1].shape),
                parameter_gradients=gradients,
                _scalar_gradients=vector,
                slice_count=count,
                forward_operation_count=count * len(dag.operations),
                reverse_operation_count=count * len(reverse.records),
                nonfinite_cotangent_count=nonfinite,
                nonfinite_parameter_gradient_count=bad_gradients,
                saved_tape_bytes=0,
                rematerialized_operation_count=0,
                peak_slice_tensor_bytes=width * schedule.layout.input_bytes,
                packed_gate_pullbacks=count // 16 if chunked else 1,
                cuda_graph_replays=count // width,
                real_batches=count // width if real else 0,
            )
    if template_subnodes is None:
        template_subnodes = sliced_batch(assignment_batches[0])
    cpu_bmm = (
        compiled_reverse
        and slicing.contraction_path_source == "native_training"
        and not torch.is_autocast_enabled("cpu")
        and not torch.are_deterministic_algorithms_enabled()
        and all(
            n.tensor.device.type == "cpu"
            and n.tensor.dtype in (torch.complex64, torch.complex128)
            and n.tensor.layout == torch.strided
            for n in template_subnodes
        )
    )
    joint_nodes: list[torch.Tensor] = []
    joint_seeds: list[torch.Tensor] = []
    template_labels = tuple(node.labels for node in template_subnodes)
    peak_slice_tensor_bytes = 0
    cuda_graph_replays = 0
    real_batches = 0
    for batch_index, assignment_batch in enumerate(assignment_batches):
        assignments = dict(assignment_batch[0])
        subnodes = (
            template_subnodes if batch_index == 0 else sliced_batch(assignment_batch)
        )
        if tuple(node.labels for node in subnodes) != template_labels:
            raise RuntimeError("TN slice assignments changed the contraction topology")
        # The slice tensors this batch materializes are the rank-local resident
        # memory of one contraction, so their peak is the measured local
        # footprint rather than an extrapolation from the whole-plan estimate.
        peak_slice_tensor_bytes = max(
            peak_slice_tensor_bytes,
            sum(
                int(node.tensor.numel()) * int(node.tensor.element_size())
                for node in subnodes
            ),
        )
        detached_inputs = {
            f"input:{index}": node.tensor.detach()
            for index, node in enumerate(subnodes)
        }
        # A real multilinear contraction with an implicit unit seed has
        # real leaf cotangents. Keep the original complex gate graph intact.
        real_inputs = (
            _real_cpu_inputs(detached_inputs)
            if cpu_bmm
            and output_cotangent is None
            and checkpoint_budget_bytes is None
            and full_tape_bytes >= 1024**2
            else None
        )
        if real_inputs is not None:
            detached_inputs = real_inputs
            real_batches += 1
        replay = None
        if (
            _task_assignments is not None
            and output_cotangent is None
            and checkpoint_budget_bytes is None
            and not compiled_reverse
            and not deferred_parameter_pullback
            and batch_size == 1
            and subnodes[0].tensor.is_cuda
        ):
            replay = _replay_slice(dag, reverse, detached_inputs)
        if replay is not None:
            output, explicit, real_replay = replay
            real_batches += int(real_replay)
            cuda_graph_replays += 1
        else:
            tape = (
                _execute_validated_forward(dag, detached_inputs, cpu_bmm=cpu_bmm)
                if checkpoints is None
                else execute_tn_forward_with_checkpoint_tape(
                    dag,
                    detached_inputs,
                    checkpoints,
                )
            )
            output = tape[dag.output_value_id]
            explicit = (
                (
                    _execute_validated_compiled_reverse(
                        dag,
                        reverse,
                        tape,
                        output_cotangent=output_cotangent,
                        cpu_bmm=cpu_bmm,
                    )
                    if compiled_reverse
                    else _execute_validated_reverse(
                        dag,
                        reverse,
                        tape,
                        output_cotangent=output_cotangent,
                    )
                )
                if checkpoints is None
                else execute_checkpointed_tn_reverse_dag(
                    dag,
                    reverse,
                    checkpoints,
                    tape,
                    output_cotangent=output_cotangent,
                )
            )
            # Drop the previous tape before allocating the next slice.
            del tape
        if real_inputs is not None:
            output = output.to(subnodes[0].tensor.dtype)
        reduced_output = output if batch_size == 1 else output.sum(dim=0)
        value_total, value_compensation = kahan_add(
            value_total, value_compensation, reduced_output
        )
        differentiable_nodes = []
        node_cotangents = []
        for index, node in enumerate(subnodes):
            value_id = f"input:{index}"
            if node.tensor.requires_grad and value_id in explicit.input_cotangents:
                differentiable_nodes.append(node.tensor)
                seed = explicit.input_cotangents[value_id]
                node_cotangents.append(
                    seed.to(node.tensor.dtype) if real_inputs is not None else seed
                )
        if deferred_parameter_pullback:
            for node_index, node_cotangent in zip(
                (
                    index
                    for index, node in enumerate(subnodes)
                    if node.tensor.requires_grad
                    and f"input:{index}" in explicit.input_cotangents
                ),
                node_cotangents,
                strict=True,
            ):
                source_node = source_nodes[node_index]
                source_cotangent = torch.zeros_like(source_node.tensor)
                source_index = tuple(
                    assignments.get(label, slice(None)) for label in source_node.labels
                )
                source_cotangent[source_index] = node_cotangent
                (
                    deferred_node_totals[node_index],
                    deferred_node_compensations[node_index],
                ) = kahan_add(
                    deferred_node_totals[node_index],
                    deferred_node_compensations[node_index],
                    source_cotangent,
                )
        elif joint_pullback:
            joint_nodes.extend(differentiable_nodes)
            joint_seeds.extend(node_cotangents)
        else:
            slice_gradients = (
                _gate_pullback(
                    differentiable_nodes,
                    parameters,
                    node_cotangents,
                    use_cpu_pair=cpu_bmm,
                )
                if differentiable_nodes and parameters
                else (None,) * len(parameters)
            )
            for index, gradient in enumerate(slice_gradients):
                if gradient is None:
                    continue
                gradient_totals[index], gradient_compensations[index] = kahan_add(
                    gradient_totals[index],
                    gradient_compensations[index],
                    gradient,
                )
        forward_operations += len(dag.operations)
        reverse_operations += len(explicit.executed_reverse_ids)
        nonfinite_cotangents += explicit.nonfinite_cotangent_count
        saved_tape_bytes = max(saved_tape_bytes, explicit.saved_tape_bytes)
        rematerialized_operations += explicit.rematerialized_operation_count

    if value_total is None:
        raise ValueError("sliced TN reverse did not execute any slices")
    if joint_nodes and parameters:
        gradient_totals = list(
            _gate_pullback(joint_nodes, parameters, joint_seeds, use_cpu_pair=cpu_bmm)
        )
    if deferred_parameter_pullback:
        deferred_nodes = tuple(
            node.tensor
            for index, node in enumerate(source_nodes)
            if node.tensor.requires_grad and deferred_node_totals[index] is not None
        )
        deferred_cotangents = tuple(
            cotangent
            for index, cotangent in enumerate(deferred_node_totals)
            if source_nodes[index].tensor.requires_grad and cotangent is not None
        )
        gradient_totals = list(
            torch.autograd.grad(
                deferred_nodes,
                parameters,
                grad_outputs=deferred_cotangents,
                allow_unused=True,
                retain_graph=True,
            )
            if deferred_nodes and parameters
            else (None,) * len(parameters)
        )
    nonfinite_parameters = _count_nonfinite_tensors(
        gradient for gradient in gradient_totals if gradient is not None
    )
    return SlicedTNExplicitReverseResult(
        value=value_total,
        parameter_gradients=tuple(gradient_totals),
        slice_count=len(assignment_records),
        cuda_graph_replays=cuda_graph_replays,
        real_batches=real_batches,
        forward_operation_count=forward_operations,
        reverse_operation_count=reverse_operations,
        nonfinite_cotangent_count=nonfinite_cotangents,
        nonfinite_parameter_gradient_count=nonfinite_parameters,
        saved_tape_bytes=saved_tape_bytes,
        peak_slice_tensor_bytes=peak_slice_tensor_bytes,
        rematerialized_operation_count=rematerialized_operations,
    )
