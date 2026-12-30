"""Compare matched sliced contractions and angle gradients on one device."""

from __future__ import annotations

from contextvars import copy_context
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from statistics import median
from time import perf_counter
from typing import Any

import torch

from benchmarks.runners.tn.default_distributed_training import _reference
from benchmarks.tensor_network_release_evidence import _speed_circuit
from flagquantum.runtime.executors.tensor_network.sliced_reverse import (
    execute_sliced_tn_explicit_reverse,
)
from flagquantum.runtime.executors.tensor_network.sliced_tasks import (
    plan_distributed_tn_slice_tasks,
)
from flagquantum.runtime.executors.tensor_network.training import _default_sliced_labels
from flagquantum.runtime.executors.tensor_network.training_cuts import (
    automatic_training_cuts,
    training_batch_width,
)
from flagquantum.simulation.tensor_network.contraction import (
    _dynamic_path_from_pair_steps,
    _slice_nodes,
)
from flagquantum.simulation.tensor_network.local import ensure_local_tensor_network_plan
from flagquantum.simulation.tensor_network.observables import (
    build_tensor_network_expectation,
)


def measure_pullback(
    device: torch.device, qubits: int = 14, layers: int = 6
) -> dict[str, Any]:
    """Isolate replay buffers and use only the runner's optional reference."""
    info: dict[str, Any] = dict(
        benchmark="matched_tn_pullback",
        qubits=qubits,
        layers=layers,
        dtype="complex128",
        device=str(device),
        torch_version=str(torch.__version__),
        cuquantum_module_present=find_spec("cuquantum") is not None,
        world_size=1,
        local_world_size=1,
        node_count=1,
        rank=0,
        distribution_semantics="single_device_fast_path",
        scalability_claim_allowed=False,
        scalability_blockers=["single_device"],
        collective_count=0,
        collective_payload_bytes_per_rank=0,
    )
    try:
        info["cotengra_version"] = version("cotengra")
    except PackageNotFoundError:
        return dict(info, status="reference_unavailable")
    return copy_context().run(_compare, device, qubits, layers, info)


def _compare(
    device: torch.device, n: int, layers: int, info: dict[str, Any]
) -> dict[str, Any]:
    import cotengra as ctg

    circuit, params = _speed_circuit(n, layers, device=device, dtype=torch.complex128)
    angles = torch.stack(params).detach().cpu()
    methods = ("native", "cotengra_torch")
    times: dict[str, list[float]] = {key: [] for key in methods}
    peaks = dict.fromkeys(methods, 0)
    errors = dict.fromkeys(methods, 0.0)
    replays = []
    for iteration in range(7):
        loss, gradient = _reference(angles, n, layers)
        expected = torch.cat((loss.reshape(1), gradient))
        with torch.no_grad():
            torch._foreach_copy_(list(params), list(angles.to(device).unbind()))
        plan = build_tensor_network_expectation(
            ensure_local_tensor_network_plan(circuit, training=True), z=[0]
        )
        if iteration == 0:
            labels = _default_sliced_labels(plan, slice_count=2, world_size=1)
            slicing = automatic_training_cuts(plan, labels)
            tasks = plan_distributed_tn_slice_tasks(
                slicing, world_size=1, local_world_size=1
            )
            assignments = tuple(task.assignments for task in tasks.tasks)
            width = training_batch_width(plan, slicing, {0: len(assignments)})
            sample = _slice_nodes(plan.nodes, dict(assignments[0]))
            path = _dynamic_path_from_pair_steps(sample, slicing.contraction_path)
            batch = max(x for node in plan.nodes for x in node.labels) + 1
            expression = ctg.array_contract_expression(
                [(batch, *node.labels) for node in sample],
                (batch, *plan.output_labels),
                shapes=[(len(assignments), *node.tensor.shape) for node in sample],
                optimize=path,
                cache=True,
            )
            del sample
            info.update(
                slice_labels=slicing.sliced_labels,
                tasks_by_rank={0: len(assignments)},
                native_batch_width=width,
            )
        for key in (methods if iteration % 2 == 0 else methods[::-1]):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            if key == "native":
                result = execute_sliced_tn_explicit_reverse(
                    plan,
                    slicing,
                    params,
                    compiled_reverse=device.type == "cpu",
                    slice_batch_size=width,
                    _task_assignments=assignments,
                )
                value = result.value.real.sum()
                grads = [g for g in result.parameter_gradients if g is not None]
                replays.append(result.cuda_graph_replays)
            else:
                members = [_slice_nodes(plan.nodes, dict(a)) for a in assignments]
                arrays = [
                    torch.stack([node.tensor for node in col])
                    for col in zip(*members, strict=True)
                ]
                value = expression(*arrays, backend="torch").real.sum()
                grads = list(torch.autograd.grad(value, params, retain_graph=True))
            actual = torch.cat((value.detach().reshape(1), torch.stack(grads)))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times[key].append(1000 * (perf_counter() - start))
            if device.type == "cuda":
                peaks[key] = max(peaks[key], torch.cuda.max_memory_allocated(device))
            observed = actual.cpu()
            torch.testing.assert_close(observed, expected, atol=1e-10, rtol=1e-8)
            errors[key] = max(errors[key], float((observed - expected).abs().max()))
            del actual, grads, value
            if key == "native":
                del result
            else:
                del arrays, members
        angles = angles - 0.05 * gradient
    return dict(
        info,
        status="verified",
        samples_ms=times,
        median_ms={k: median(v[2:]) for k, v in times.items()},
        peak_allocated_bytes=peaks if device.type == "cuda" else None,
        max_abs_error=errors,
        native_graph_replays=replays,
    )
