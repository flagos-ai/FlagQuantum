"""Check the public TN training defaults against a CPU reference trajectory."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from contextvars import copy_context
from typing import Any

import torch
import torch.distributed as dist

from benchmarks.tensor_network_release_evidence import _speed_circuit
from flagquantum import Circuit
from flagquantum.experimental.distributed import train_distributed_tensor_network


def _training_case(
    qubits: int, layers: int, device: torch.device, rx_readout: bool
) -> tuple[Circuit, list[torch.Tensor]]:
    circuit, parameters = _speed_circuit(
        qubits, layers, device=device, dtype=torch.complex128
    )
    if rx_readout:
        # Reuse the first layer's parameters to test both complex amplitudes
        # and accumulation from two gate families at the same leaf.
        for wire in range(qubits):
            circuit.rx(wire, theta=parameters[wire])
        for wire in range(qubits):
            circuit.cx(wire, (wire + 1) % qubits)
    return circuit, parameters


def _reference(
    angles: torch.Tensor,
    qubits: int,
    layers: int,
    rx_readout: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use an independent transfer matrix for wide, shallow RY rings."""
    if qubits >= 32 and not rx_readout and 1 <= layers <= 4:
        from benchmarks.runners.tn.ring_reference import ring_reference

        return ring_reference(angles, qubits, layers)
    circuit, parameters = _training_case(
        qubits, layers, torch.device("cpu"), rx_readout
    )
    with torch.no_grad():
        for parameter, angle in zip(parameters, angles, strict=True):
            parameter.copy_(angle)
    loss = circuit.expectation_ps(z=[0]).real.sum()
    return loss.detach(), torch.stack(torch.autograd.grad(loss, parameters))


def measure_default_training(
    device: torch.device,
    *,
    qubits: int = 10,
    layers: int = 5,
    sliced_labels: tuple[int, ...] | None = None,
    rx_readout: bool = False,
    slice_count: int = 2,
) -> dict[str, Any]:
    """Keep the per-context schedule and replay buffers local to one case."""
    return copy_context().run(
        _measure_case, device, qubits, layers, sliced_labels, rx_readout, slice_count
    )


def _measure_case(
    device: torch.device,
    qubits: int,
    layers: int,
    sliced_labels: tuple[int, ...] | None,
    rx_readout: bool,
    slice_count: int,
) -> dict[str, Any]:
    """Time synchronized one-step calls, including default planning and SGD."""

    # For a binary ring, the default planner increases the cut count
    # until every rank owns work. Keep that same workload on rank zero.
    minimum = (dist.get_world_size() - 1).bit_length()

    def trajectory(group: Any) -> dict[str, Any]:
        count = slice_count if group is None else max(slice_count, minimum)
        return _trajectory(
            device, group, qubits, layers, sliced_labels, rx_readout, count
        )

    return _measure_pair(trajectory)


def _measure_pair(trajectory: Callable[[Any], dict[str, Any]]) -> dict[str, Any]:
    """Measure the same slices on the worker group and then on rank zero."""
    world = dist.get_world_size()
    if world < 2:
        raise ValueError("the default training check requires at least two ranks")
    paired = trajectory(None)
    # Keep the distributed measurement first so its cold sample includes setup.
    # Other ranks wait outside the singleton run.
    group = dist.new_group(ranks=[0])
    if dist.get_rank() == 0:
        try:
            single = trajectory(group)
        finally:
            dist.destroy_process_group(group)
        if single["slice_labels"] != paired["slice_labels"] or single[
            "tasks_by_rank"
        ] != {0: sum(paired["tasks_by_rank"].values())}:
            raise RuntimeError("single and paired training partitions differ")
        paired["single_rank"] = single
        speedup = single["median_step_ms"] / paired["median_step_ms"]
        paired["rank_speedup"] = speedup
        paired["rank_efficiency"] = speedup / world
        if world == 2:
            paired["two_rank_speedup"] = speedup
            paired["two_rank_efficiency"] = speedup / world
    dist.barrier()
    return paired


def _trajectory(
    device: torch.device,
    group: Any,
    qubits: int,
    layers: int,
    sliced_labels: tuple[int, ...] | None,
    rx_readout: bool,
    slice_count: int,
    *,
    z_wires: tuple[int, ...] = (0,),
) -> dict[str, Any]:
    circuit, parameters = _training_case(qubits, layers, device, rx_readout)
    local_ms = []
    reduction_ms = []
    optimizer_ms = []
    reference = torch.stack(parameters).detach().cpu()
    timings = []
    replays = []
    widths = []
    real_batches = []
    packed_pullbacks = []
    reductions = []
    errors = {"loss": 0.0, "gradient": 0.0, "parameter": 0.0}
    allocated = []
    peaks = []
    for _ in range(7):
        expected, gradient = _reference(reference, qubits, layers, rx_readout)
        before = torch.stack(parameters).detach().cpu()
        dist.barrier(group=group)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            allocated.append(torch.cuda.memory_allocated(device))
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        result = train_distributed_tensor_network(
            circuit,
            parameters,
            steps=1,
            observable=dict.fromkeys(z_wires, "z"),
            process_group=group,
            sliced_labels=sliced_labels,
            slice_count=slice_count,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        if device.type == "cuda":
            peaks.append(torch.cuda.max_memory_allocated(device))
        duration = torch.tensor(elapsed * 1000, device=device, dtype=torch.float64)
        dist.all_reduce(duration, op=dist.ReduceOp.MAX, group=group)
        timings.append(duration.item())
        reverse = result.step_records[0]["reverse"]
        local_ms.append(1000 * reverse["local_execution_seconds"])
        reduction_ms.append(1000 * reverse["collective_seconds"])
        optimizer_ms.append(
            1000 * result.step_records[0]["optimizer"]["execution_seconds"]
        )
        replays.append(reverse["local_cuda_graph_replays"])
        widths.append(reverse["local_slice_batch_size"])
        real_batches.append(reverse["local_real_batches"])
        packed_pullbacks.append(reverse["local_packed_gate_pullbacks"])
        reductions.append(reverse["collective_count"])
        if (
            min(result.tasks_by_rank.values()) < 1
            or result.nonfinite_parameter_gradient_count
        ):
            raise RuntimeError("missing rank work or nonfinite TN gradient")
        after = torch.stack(parameters).detach().cpu()
        reference = reference - result.learning_rate * gradient
        observed = (before - after) / result.learning_rate
        for key, actual, target in (
            ("loss", expected.new_tensor(result.final_loss), expected),
            ("gradient", observed, gradient),
            ("parameter", after, reference),
        ):
            torch.testing.assert_close(actual, target, rtol=1e-8, atol=1e-10)
            errors[key] = max(errors[key], (actual - target).abs().max().item())
    summary = result.summary()
    return dict(
        device=str(device),
        torch_version=str(torch.__version__),
        dtype="complex128",
        qubits=qubits,
        z_wires=z_wires,
        layers=layers,
        requested_slice_count=slice_count,
        cut_selection="automatic" if sliced_labels is None else "explicit",
        parameters=len(parameters),
        world_size=result.world_size,
        local_world_size=result.local_world_size,
        node_count=result.node_count,
        rank=result.rank,
        slice_labels=result.slice_labels,
        task_plan_identity=result.task_plan_identity,
        tasks_by_rank=result.tasks_by_rank,
        parameter_owner_ranks=result.parameter_owner_ranks,
        local_memory_bytes_by_rank=result.local_memory_bytes_by_rank,
        local_peak_cuda_allocated_bytes=max(peaks) if peaks else None,
        local_cuda_allocated_before_bytes=allocated,
        local_cuda_peak_bytes=peaks,
        reverse_payload_bytes_per_rank_last_step=result.communication_bytes,
        optimizer_payload_bytes_per_rank=result.step_records[0]["optimizer"][
            "collective_payload_bytes_per_rank"
        ],
        distribution_semantics=(
            summary["distribution_semantics"]
            if result.world_size > 1
            else "single_rank"
        ),
        scalability_claim_allowed=summary["scalability_claim_allowed"],
        scalability_blockers=result.scalability_blockers,
        warmup_updates=2,
        timed_updates=5,
        slowest_rank_ms=timings,
        rx_readout=rx_readout,
        rank_reverse_ms=local_ms,
        rank_reduction_ms=reduction_ms,
        rank_optimizer_ms=optimizer_ms,
        local_cuda_graph_replays=replays,
        local_slice_batch_sizes=widths,
        local_real_batches=real_batches,
        local_packed_gate_pullbacks=packed_pullbacks,
        reverse_collective_counts=reductions,
        median_step_ms=statistics.median(timings[2:]),
        max_abs_error=errors,
    )
