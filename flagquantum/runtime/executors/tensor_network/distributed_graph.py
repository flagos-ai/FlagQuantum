"""Rank-owned CUDA replay for replicated inputs and a replicated loss."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True)
class DistributedTrainingGraph:
    """Every rank must replay and differentiate the same replicated objective."""

    _layout: _Layout
    _graph: TrainingPairGraph
    tasks: tuple[DistributedTNSliceTask, ...]
    _process_group: Any | None

    def run(self, nodes: Sequence[TensorNetworkNode]) -> torch.Tensor:
        """Sum rank-owned outputs and return full gradients to replicated inputs."""
        packed = self._layout.pack(nodes, training=True)
        replicate = cast(
            Callable[[torch.Tensor, Any | None], torch.Tensor], _ReplicatedInput.apply
        )
        bound = self._layout.bind(replicate(packed, self._process_group))

        def replay(task: DistributedTNSliceTask) -> torch.Tensor:
            return self._graph.run(_slice_nodes(bound, dict(task.assignments)))

        partial = replay(self.tasks[0])
        for task in self.tasks[1:]:
            partial = partial + replay(task)
        return _all_reduce_sum_autograd(
            partial.contiguous(), process_group=self._process_group
        )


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
    return DistributedTrainingGraph(layout, graph, tasks, group)
