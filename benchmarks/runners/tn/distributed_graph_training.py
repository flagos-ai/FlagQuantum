"""Compare single-device and rank-owned training inside a two-rank NCCL job."""

from __future__ import annotations

import statistics
import time
from typing import Any

import torch
import torch.distributed as dist

from benchmarks.runners.tn.vqe_graph_training import _bind, _circuit, _energy, _ising
from flagquantum.runtime.executors.tensor_network.distributed_graph import (
    capture_distributed_training,
)
from flagquantum.runtime.executors.tensor_network.graph_replay import (
    capture_training_pair_steps,
)
from flagquantum.simulation.tensor_network.local import build_local_tensor_network


def measure_distributed_training(device: torch.device) -> dict[str, Any]:
    """Time synchronized wall steps and compare every rank with rank zero."""
    n = 16
    rank = dist.get_rank()
    initial = torch.linspace(-0.8, 1.1, 2 * n)
    plan = build_local_tensor_network(
        _circuit(initial), device=device, dtype=torch.complex64
    )
    h = _ising(n, device)
    bond = next(node.labels[-2] for node in plan.nodes if node.name == "0:ry")
    distributed = capture_distributed_training(
        plan.nodes, plan.output_labels, sliced_labels=(bond,), local_world_size=2
    )
    single = (
        capture_training_pair_steps(
            plan.nodes, plan.output_labels, plan.quality_greedy_path()
        )
        if rank == 0
        else None
    )
    times: dict[str, list[float]] = {"single": [], "distributed": []}
    reference = []
    errors = dict(energy=0.0, gradient=0.0, parameters=0.0)
    for mode, graph in (("single", single), ("distributed", distributed)):
        theta = initial.to(device).clone().requires_grad_()
        for i in range(14):
            dist.barrier()
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            if graph is not None:
                state = graph.run(_bind(plan.nodes, theta))
                loss = _energy(state, h)
                (grad,) = torch.autograd.grad(loss, theta)
                with torch.no_grad():
                    theta.add_(grad, alpha=-0.03)
                torch.cuda.synchronize(device)
                elapsed = (time.perf_counter() - start) * 1000
                result = torch.cat((loss.detach().view(1), grad, theta.detach()))
            else:
                elapsed = 0.0
                result = theta.new_empty(1 + 2 * theta.numel())
            ms = torch.tensor([elapsed], device=device, dtype=torch.float64)
            dist.all_reduce(ms, op=dist.ReduceOp.MAX)
            if i >= 2:
                times[mode].append(ms.item())
            if mode == "single":
                dist.broadcast(result, src=0)
                reference.append(result)
            else:
                delta = (result - reference[i]).abs()
                dist.all_reduce(delta, op=dist.ReduceOp.MAX)
                torch.testing.assert_close(
                    delta, torch.zeros_like(delta), atol=5e-5, rtol=0
                )
                for key, chunk in zip(
                    errors, delta.split([1, 2 * n, 2 * n]), strict=True
                ):
                    errors[key] = max(errors[key], chunk.max().item())
    medians = {k: statistics.median(v) for k, v in times.items()}
    return dict(
        device=torch.cuda.get_device_name(device),
        torch_version=torch.__version__,
        qubits=n,
        parameters=2 * n,
        rank=rank,
        world_size=dist.get_world_size(),
        slice_indices=[task.task_index for task in distributed.tasks],
        bond=bond,
        warmup_updates=2,
        timed_updates=12,
        median_step_ms=medians,
        speedup=medians["single"] / medians["distributed"],
        max_abs_error=errors,
        initial_energy=reference[0][0].item(),
        last_pre_update_energy=result[0].item(),
    )
