"""Rank-owned CUDA replay for replicated inputs and a replicated loss."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch
import torch.distributed as dist

from flagquantum.runtime.distributed.scope_state import _resolve_process_group
from flagquantum.simulation.tensor_network.auto_slice import (
    plan_rank_slices,
    plan_reconfigured_slices,
)
from flagquantum.simulation.tensor_network.contraction import (
    _build_slicing_plan,
    _slice_nodes,
)
from flagquantum.simulation.tensor_network.models import TensorNetworkNode
from flagquantum.simulation.tensor_network.path_search import (
    _contract_nodes_quality_multistart,
)

from .execution import _all_reduce_sum_autograd
from .graph_replay import TrainingPairGraph, _Layout, capture_training_pair_steps
from .sliced_tasks import DistributedTNSliceTask, plan_distributed_tn_slice_tasks


class _ReplicatedInput(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, packed: torch.Tensor, process_group: Any | None = None
    ) -> torch.Tensor:
        ctx.process_group = _resolve_process_group(process_group)
        return packed

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        # The output SUM passes one identical seed to each rank. Combine
        # contributions only after autograd has scattered all local slices.
        total = grad.contiguous().clone()
        dist.all_reduce(
            torch.view_as_real(total),
            op=dist.ReduceOp.SUM,
            group=ctx.process_group,
        )
        return (total, None)


# Bound both the temporary CPU range and retained int64 indices per rank.
_MAX_INDEX_ELEMENTS = 1 << 20


@torch.inference_mode(False)
def _packed_slice_indices(
    layout: _Layout, tasks: Sequence[DistributedTNSliceTask]
) -> tuple[torch.Tensor, ...]:
    """Apply the original slicing rules to offsets once during capture.

    Pack flattens in logical order, even for transposed or conjugated gates.
    Each index vector is a subset of that order. Autograd scatters a slice's
    gradient into the full packed input before the one replicated-input SUM.
    """
    size = sum(shape.numel() for _, _, shape in layout.slots)
    if size * len(tasks) > _MAX_INDEX_ELEMENTS:
        return ()
    offsets = layout.bind(torch.arange(size, dtype=torch.long, device="cpu"))
    indices = []
    for task in tasks:
        sliced = _slice_nodes(offsets, dict(task.assignments))
        flat = torch.cat([node.tensor.reshape(-1) for node in sliced])
        indices.append(flat.to(layout.device))
    return tuple(indices)


@dataclass(frozen=True)
class DistributedTrainingGraph:
    """Every rank must replay and differentiate the same replicated objective."""

    _layout: _Layout
    _graph: TrainingPairGraph
    tasks: tuple[DistributedTNSliceTask, ...]
    _process_group: Any | None
    _indices: tuple[torch.Tensor, ...] = field(default=(), repr=False, compare=False)

    def run(self, nodes: Sequence[TensorNetworkNode]) -> torch.Tensor:
        """Sum rank-owned outputs and return full gradients to replicated inputs."""
        packed = self._layout.pack(nodes, training=True)
        replicate = cast(
            Callable[[torch.Tensor, Any | None], torch.Tensor], _ReplicatedInput.apply
        )
        shared = replicate(packed, self._process_group)
        if self._indices:
            partial = self._graph._run_packed(shared.index_select(0, self._indices[0]))
            for index in self._indices[1:]:
                partial = partial + self._graph._run_packed(
                    shared.index_select(0, index)
                )
        else:
            partial = self._replay_nodes(shared)
        return _all_reduce_sum_autograd(
            partial.contiguous(), process_group=self._process_group
        )

    def _replay_nodes(self, shared: torch.Tensor) -> torch.Tensor:
        """Keep the original view-based route for large index sets."""
        bound = self._layout.bind(shared)

        def replay(task: DistributedTNSliceTask) -> torch.Tensor:
            return self._graph.run(_slice_nodes(bound, dict(task.assignments)))

        partial = replay(self.tasks[0])
        for task in self.tasks[1:]:
            partial = partial + replay(task)
        return partial


def capture_distributed_training(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    *,
    sliced_labels: Sequence[int] | None = None,
    local_world_size: int,
    max_slices: int = 4096,
    reconfigure: bool = False,
    process_group: object | None = None,
) -> DistributedTrainingGraph:
    """Capture one representative path per rank using the active process group."""
    if not dist.is_initialized():
        raise RuntimeError("initialize the distributed process group before capture")
    group = _resolve_process_group(process_group)
    world = dist.get_world_size(group)
    layout = _Layout.from_nodes(nodes, training=True)
    if sliced_labels is None:
        base = _contract_nodes_quality_multistart(nodes, output_labels, repeats=1)
        planner = plan_reconfigured_slices if reconfigure else plan_rank_slices
        slicing = planner(
            nodes, output_labels, base, world_size=world, max_slices=max_slices
        )
    else:
        if reconfigure:
            raise ValueError("subtree reconfiguration requires automatic slicing")
        slicing = _build_slicing_plan(
            nodes,
            output_labels,
            sliced_labels=sliced_labels,
            contraction_strategy="greedy",
        )
        if not world <= slicing.n_slices <= max_slices:
            raise ValueError("need at least one slice per rank and at most max_slices")
    plan = plan_distributed_tn_slice_tasks(
        slicing, world_size=world, local_world_size=local_world_size
    )
    rank = dist.get_rank(group)
    tasks = tuple(task for task in plan.tasks if task.owner_rank == rank)
    sample = _slice_nodes(nodes, dict(tasks[0].assignments))
    steps = slicing.contraction_path or _contract_nodes_quality_multistart(
        sample, output_labels, repeats=1
    )
    graph = capture_training_pair_steps(sample, output_labels, steps)
    return DistributedTrainingGraph(
        layout, graph, tasks, group, _packed_slice_indices(layout, tasks)
    )
