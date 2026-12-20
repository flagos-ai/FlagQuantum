"""Compare serial native and pinned cotengra hyper trials on one clock policy."""

from __future__ import annotations

import random
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.simulation.tensor_network.auto_slice import plan_rank_slices
from flagquantum.simulation.tensor_network.contraction import (
    _dynamic_path_from_pair_steps,
    _pair_steps_from_dynamic_path,
    _slice_nodes,
)
from flagquantum.simulation.tensor_network.hyper_slice import (
    HyperSliceResult,
    _search,
    search_hyper_slices,
)
from flagquantum.simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkSlicingPlan,
)


def _reference_trial(
    options: dict[str, Any],
    seed: int,
    inputs: tuple[tuple[int, ...], ...],
    output: tuple[int, ...],
    dims: dict[int, int],
) -> tuple[Any, dict[str, Any]]:
    import cotengra as ctg

    state = random.getstate()
    try:
        random.seed(seed)
        optimizer = ctg.HyperOptimizer(**options)
        tree = optimizer.search(inputs, output, dims)
        return tree, optimizer.best["params"]
    finally:
        random.setstate(state)


def measure_hyper(
    plan: TensorNetworkContractionPlan, reference: bool, seconds: float = 0.5
) -> HyperSliceResult:
    opts = dict(world_size=2, max_slices=2, max_time=seconds, max_repeats=128, seed=42)
    if reference:
        return _search(plan.nodes, plan.output_labels, trial=_reference_trial, **opts)
    return search_hyper_slices(plan.nodes, plan.output_labels, **opts)


def benchmark_hyper(
    plan: TensorNetworkContractionPlan, reference: bool, distributed: bool
) -> tuple[TensorNetworkSlicingPlan, dict[str, Any]]:
    """Broadcast one winning binary cut and path so ranks cannot diverge on time."""
    metadata = {}
    seconds = 0.5
    primary = not distributed or dist.get_rank() == 0
    if primary:
        result = measure_hyper(plan, reference, seconds)
        slicing = result.plan
        metadata = dict(
            budget_ms=1000 * seconds,
            search_ms=1000 * result.elapsed_seconds,
            trials=result.trials,
            winning_trial=result.winning_trial,
            parameters=result.parameters,
        )
    if distributed:
        device = plan.nodes[0].tensor.device
        if primary:
            (cut,) = slicing.sliced_labels
            sample = _slice_nodes(plan.nodes, {cut: 0})
            path = _dynamic_path_from_pair_steps(sample, slicing.contraction_path)
            packet = torch.tensor([(cut, 0), *path], device=device, dtype=torch.int64)
        else:
            packet = torch.empty((len(plan.nodes), 2), device=device, dtype=torch.int64)
        dist.broadcast(packet, src=0)
        if not primary:
            header, *pairs = packet.tolist()
            steps = _pair_steps_from_dynamic_path(plan.nodes, plan.output_labels, pairs)
            slicing = plan_rank_slices(
                plan.nodes,
                plan.output_labels,
                steps,
                world_size=2,
                max_slices=2,
                sliced_labels=(header[0],),
            )
    return slicing, metadata
