"""Isolate slice placement from rank effects during two-device reverse."""

from collections.abc import Callable
from contextvars import copy_context
from dataclasses import replace
from typing import Any

import torch
import torch.distributed as dist

from benchmarks.runners.tn.default_distributed_training import (
    _reference,
    _training_case,
)
from flagquantum.runtime.executors.tensor_network import slice_replay
from flagquantum.runtime.executors.tensor_network.distributed_sliced_reverse import (
    execute_distributed_sliced_tn_explicit_reverse,
)
from flagquantum.runtime.executors.tensor_network.sliced_tasks import (
    DistributedTNSliceTaskPlan,
    _identity,
    plan_distributed_tn_slice_tasks,
)
from flagquantum.runtime.executors.tensor_network.training import _default_sliced_labels
from flagquantum.runtime.executors.tensor_network.training_cuts import (
    automatic_training_cuts,
    training_batch_width,
)
from flagquantum.simulation.tensor_network.local import ensure_local_tensor_network_plan
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)


def _exchange(plan: DistributedTNSliceTaskPlan) -> DistributedTNSliceTaskPlan:
    if plan.world_size != 2 or plan.local_world_size != 2:
        raise ValueError("slice exchange requires two local ranks")
    tasks = tuple(
        replace(t, owner_rank=1 - t.owner_rank, owner_local_rank=1 - t.owner_local_rank)
        for t in plan.tasks
    )
    swapped = replace(plan, tasks=tasks)
    swapped = replace(swapped, identity=_identity(swapped._payload()))
    swapped.validate()
    return swapped


def measure_slice_placement(
    device: torch.device, baseline: dict[str, Any]
) -> dict[str, Any]:
    """Compare the same fixed operands under original and exchanged ownership."""
    return copy_context().run(_measure, device, baseline)


def _time_local_graph(device: torch.device, replays: int) -> list[float]:
    """Time the final uploaded batch alone after all placement measurements."""
    if device.type != "cuda" or not replays:
        return []
    entry = slice_replay._last.get()
    if entry is None or entry.buffer.device != device:
        return []
    # Reuse the final capture and its exact inputs. Time upload, graph and
    # output clone on the caller stream, excluding gate VJP and collectives.
    rows = entry.buffer.clone()
    event: Callable[..., torch.cuda.Event] = torch.cuda.Event
    start = event(enable_timing=True)
    end = event(enable_timing=True)
    stream = torch.cuda.current_stream(device)
    samples = []
    expected = entry.graph.replay(upload=(entry.buffer, rows))
    for index in range(7):
        start.record(stream)
        actual = entry.graph.replay(upload=(entry.buffer, rows))
        end.record(stream)
        end.synchronize()
        if index >= 2:
            samples.append(start.elapsed_time(end))
        torch.testing.assert_close(actual, expected)
    return samples


def _measure(device: torch.device, baseline: dict[str, Any]) -> dict[str, Any]:
    if dist.get_world_size() != 2 or baseline["local_world_size"] != 2:
        raise ValueError("slice exchange requires two local ranks")
    n, layers, rx = baseline["qubits"], baseline["layers"], baseline["rx_readout"]
    circuit, params = _training_case(n, layers, device, rx)
    loss, grad = _reference(torch.stack(params).detach().cpu(), n, layers, rx)
    ket = ensure_local_tensor_network_plan(circuit, training=True)
    expectation = build_tensor_network_expectation(ket, z=[0])
    labels = _default_sliced_labels(expectation, slice_count=2, world_size=2)
    slicing = automatic_training_cuts(expectation, labels)
    default = plan_distributed_tn_slice_tasks(slicing, world_size=2, local_world_size=2)
    if default.identity != baseline["task_plan_identity"]:
        raise RuntimeError("slice exchange requires the measured default plan")
    plans = (default, _exchange(default))
    width = training_batch_width(expectation, slicing, baseline["tasks_by_rank"])
    rank = dist.get_rank()
    owners = baseline["parameter_owner_ranks"]
    target = grad.clone()
    for i, owner in enumerate(owners):
        if owner != rank:
            target[i] = 0
    # Warm both placements before alternating them within the same replay
    # context. Only the local assignment values change between calls.
    order = (0, 1, 1, 0) * 3
    local_ms = []
    collective_ms = []
    worst = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for index, placement in enumerate((0, 1, *order)):
        dist.barrier()
        result = execute_distributed_sliced_tn_explicit_reverse(
            expectation,
            slicing,
            plans[placement],
            params,
            gradient_reduction="owner_reduce",
            slice_batch_size=width,
            compiled_reverse=(device.type == "cpu" or width > 1)
            and slicing.contraction_path_source == "native_training",
            _ket_count=len(ket.nodes),
        )
        if (
            result.parameter_gradient_owner_ranks != tuple(owners)
            or result.nonfinite_cotangent_count
            or result.nonfinite_parameter_gradient_count
        ):
            raise RuntimeError("invalid gradients or changed parameter ownership")
        actual = torch.stack(result.parameter_gradients).detach().cpu()
        value = result.value.detach().cpu().reshape(()).real
        torch.testing.assert_close(value, loss, rtol=1e-8, atol=1e-10)
        torch.testing.assert_close(actual, target, rtol=1e-8, atol=1e-10)
        worst = max(
            worst, float((value - loss).abs()), float((actual - target).abs().max())
        )
        if index >= 2:
            local_ms.append(1000 * result.local_execution_seconds)
            collective_ms.append(1000 * result.collective_seconds)
    return dict(
        reverse=result.summary(),
        device=str(device),
        qubits=n,
        rx_readout=rx,
        slice_labels=slicing.sliced_labels,
        plan_identities=[p.identity for p in plans],
        slice_indices=[
            [t.task_index for t in p.tasks if t.owner_rank == rank] for p in plans
        ],
        placement=order,
        local_ms=local_ms,
        collective_ms=collective_ms,
        max_abs_error=worst,
        peak_allocated_bytes=(
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        last_batch_replay_ms=_time_local_graph(device, result.local_cuda_graph_replays),
    )
