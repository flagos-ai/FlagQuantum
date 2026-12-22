"""Measure full-state contractions with one fixed path and different cuts."""

from __future__ import annotations

import statistics
import time
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import torch
import torch.distributed as dist

from benchmarks.runners.tn.hyper_slice_budget import benchmark_hyper
from benchmarks.runners.tn.vqe_graph_training import _circuit
from flagquantum.runtime.executors.tensor_network.sliced_tasks import (
    plan_distributed_tn_slice_tasks,
)
from flagquantum.simulation.tensor_network.auto_slice import (
    plan_rank_slices,
    plan_reconfigured_slices,
)
from flagquantum.simulation.tensor_network.contraction import (
    _dynamic_path_from_pair_steps,
    _slice_nodes,
)
from flagquantum.simulation.tensor_network.local import build_local_tensor_network
from flagquantum.simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkSlicingPlan,
)
from flagquantum.simulation.tensor_network.path_search import _label_dims
from flagquantum.simulation.tensor_network.stages import execute_pair_steps


def _reference_cut(plan: TensorNetworkContractionPlan) -> tuple[int, ...]:
    import cotengra as ctg

    tree = ctg.ContractionTree.from_path(
        tuple(node.labels for node in plan.nodes),
        plan.output_labels,
        _label_dims(plan.nodes),
        path=_dynamic_path_from_pair_steps(plan.nodes, plan.quality_greedy_path()),
    )
    cuts, _ = ctg.SliceFinder(tree, target_slices=2, allow_outer=False, seed=0).search(
        max_repeats=16
    )
    return tuple(sorted(cuts))


def _workload(n: int, device: torch.device) -> TensorNetworkContractionPlan:
    return build_local_tensor_network(
        _circuit(torch.linspace(-0.8, 1.1, 2 * n)), device=device, dtype=torch.complex64
    )


def _contract(
    plan: TensorNetworkContractionPlan,
    slicing: TensorNetworkSlicingPlan,
    owned: list[dict[int, int]],
    distributed: bool,
) -> torch.Tensor:
    result = None
    for assignment in owned:
        part = execute_pair_steps(
            _slice_nodes(plan.nodes, assignment),
            plan.output_labels,
            slicing.contraction_path,
        ).contiguous()
        if result is None:
            result = part
        else:
            result.add_(part)
    assert result is not None
    if distributed:
        dist.all_reduce(torch.view_as_real(result))
    return result


@torch.no_grad()
def measure_slices(
    device: torch.device, *, distributed: bool = False
) -> list[dict[str, Any]]:
    """Compare two serial or rank-owned slices with unsliced execution."""
    world = dist.get_world_size() if distributed else 1
    rank = dist.get_rank() if distributed else 0
    if world not in (1, 2):
        raise ValueError("benchmark requires one or two ranks")
    try:
        reference = version("cotengra") if not distributed else None
    except PackageNotFoundError:
        reference = None
    reports = []
    for n in (20, 24, 28):
        plan = _workload(n, device)
        steps = plan.quality_greedy_path()
        expected = execute_pair_steps(
            plan.nodes, plan.output_labels, steps
        ).contiguous()
        torch.cuda.synchronize(device)
        cases = {}
        for mode in (
            "unsliced",
            "manual",
            "auto",
            "subtree",
            "cotengra",
            "hyper",
            "hyper_cotengra",
        ):
            if mode in ("cotengra", "hyper_cotengra") and reference != "0.8.3":
                continue
            if mode == "unsliced" and distributed:
                continue
            start = time.perf_counter()
            cuts = None
            if mode == "manual":
                cuts = (
                    next(node.labels[-2] for node in plan.nodes if node.name == "0:ry"),
                )
            elif mode == "cotengra":
                cuts = _reference_cut(plan)
            elif mode == "unsliced":
                cuts = ()
            metadata = {}
            if mode in ("hyper", "hyper_cotengra"):
                slicing, metadata = benchmark_hyper(
                    plan, mode == "hyper_cotengra", distributed
                )
            elif mode == "subtree":
                slicing = plan_reconfigured_slices(
                    plan.nodes, plan.output_labels, steps, world_size=2, max_slices=2
                )
            else:
                slicing = plan_rank_slices(
                    plan.nodes,
                    plan.output_labels,
                    steps,
                    world_size=1 if mode == "unsliced" else 2,
                    sliced_labels=cuts,
                    max_slices=2,
                )
            selection_ms = metadata.get("cold_ms", 1000 * (time.perf_counter() - start))
            tasks = plan_distributed_tn_slice_tasks(
                slicing, world_size=world, local_world_size=world
            ).tasks
            owned = [dict(t.assignments) for t in tasks if t.owner_rank == rank]

            actual = _contract(plan, slicing, owned, distributed)
            # Limit validation workspace even when the full result is 2 GiB.
            errors = []
            for x, y in zip(
                actual.flatten().split(1 << 20),
                expected.flatten().split(1 << 20),
                strict=True,
            ):
                errors.append((x - y).abs().max())
            err = torch.stack(errors).max()
            if distributed:
                dist.all_reduce(err, op=dist.ReduceOp.MAX)
            if not err.item() <= 2e-6:
                raise AssertionError(
                    f"{mode} differs from unsliced state by {err.item()}"
                )
            del x, y, actual
            times = []
            peak = 0
            for _ in range(5):
                if distributed:
                    dist.barrier()
                torch.cuda.synchronize(device)
                base = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter()
                output = _contract(plan, slicing, owned, distributed)
                torch.cuda.synchronize(device)
                elapsed = 1000 * (time.perf_counter() - start)
                memory = torch.cuda.max_memory_allocated(device) - base
                del output
                if distributed:
                    stats = torch.tensor(
                        [elapsed, memory], device=device, dtype=torch.float64
                    )
                    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
                    elapsed, memory = stats.tolist()
                times.append(elapsed)
                peak = max(peak, int(memory))
            cases[mode] = dict(
                **metadata,
                labels=slicing.sliced_labels,
                source=slicing.contraction_path_source,
                total_cost=slicing.total_estimated_cost,
                peak_elements=slicing.peak_size,
                selection_ms=selection_ms,
                median_ms=statistics.median(times),
                samples_ms=times,
                peak_allocated_bytes=peak,
                max_abs_error=err.item(),
            )
        reports.append(
            dict(
                network="Ising ansatz full state",
                qubits=n,
                world_size=world,
                cotengra_version=reference,
                cases=cases,
            )
        )
        del expected
    return reports
