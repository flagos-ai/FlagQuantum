"""Compare serial native and pinned cotengra hyper trials on one clock policy."""

from __future__ import annotations

import random
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.runtime.executors.tensor_network.reusable_hyper import (
    ReusableHyperSliceOptimizer,
)
from flagquantum.simulation.tensor_network.auto_slice import plan_rank_slices
from flagquantum.simulation.tensor_network.contraction import (
    _dynamic_path_from_pair_steps,
    _pair_steps_from_dynamic_path,
    _slice_nodes,
)
from flagquantum.simulation.tensor_network.hyper_slice import (
    HyperSliceResult,
    _search,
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


def _cached_search(
    plan: TensorNetworkContractionPlan, options: dict[str, Any]
) -> tuple[HyperSliceResult, dict[str, Any]]:
    with TemporaryDirectory() as directory:
        start = time.perf_counter()
        cold, hit = ReusableHyperSliceOptimizer(directory).search(
            plan.nodes, plan.output_labels, **options
        )
        cold_ms = 1000 * (time.perf_counter() - start)
        if hit:
            raise RuntimeError("expected an empty plan cache")
        samples = []
        for _ in range(5):
            start = time.perf_counter()
            restored, hit = ReusableHyperSliceOptimizer(directory).search(
                plan.nodes, plan.output_labels, cache_only=True, **options
            )
            samples.append(1000 * (time.perf_counter() - start))
            if not hit or restored != cold:
                raise RuntimeError("persistent plan did not round trip")
        return restored, dict(
            cold_ms=cold_ms,
            read_ms=samples,
            median_read_ms=statistics.median(samples),
            record_bytes=next(Path(directory).rglob("*.json")).stat().st_size,
        )


def benchmark_hyper(
    plan: TensorNetworkContractionPlan, reference: bool, distributed: bool
) -> tuple[TensorNetworkSlicingPlan, dict[str, Any]]:
    """Broadcast one winning binary cut and path so ranks cannot diverge on time."""
    metadata = {}
    seconds = 0.5
    primary = not distributed or dist.get_rank() == 0
    if primary:
        options: dict[str, Any] = dict(
            world_size=2, max_slices=2, max_time=seconds, max_repeats=128, seed=42
        )
        cache_stats = {}
        if reference:
            result = _search(
                plan.nodes, plan.output_labels, trial=_reference_trial, **options
            )
        else:
            result, cache_stats = _cached_search(plan, options)
        slicing = result.plan
        metadata = dict(
            **cache_stats,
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
