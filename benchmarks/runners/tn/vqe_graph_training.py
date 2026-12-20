"""Measure complete SGD steps for a fixed transverse-field Ising ansatz."""

from __future__ import annotations

import statistics
import time
from dataclasses import replace
from typing import Any

import torch

from flagquantum import Circuit
from flagquantum.runtime.executors.tensor_network.graph_replay import (
    capture_training_pair_steps,
)
from flagquantum.simulation.tensor_network.local import build_local_tensor_network
from flagquantum.simulation.tensor_network.models import TensorNetworkNode
from flagquantum.simulation.tensor_network.stages import execute_pair_steps


def _circuit(theta: torch.Tensor) -> Circuit:
    n = theta.numel() // 2
    circuit = Circuit(n)
    for layer in range(2):
        for i in range(n):
            circuit.ry(i, theta=theta[layer * n + i])
        for i in range(n):
            circuit.cx(i, (i + 1) % n)
    return circuit


def _bind(
    nodes: tuple[TensorNetworkNode, ...], theta: torch.Tensor
) -> tuple[TensorNetworkNode, ...]:
    half = theta / 2
    c, s = half.cos(), half.sin()
    matrices = torch.stack((c, -s, s, c), dim=-1).to(torch.complex64)
    rotations = iter(matrices.unbind())
    return tuple(
        (
            replace(node, tensor=next(rotations).view_as(node.tensor))
            if node.name.endswith(":ry")
            else node
        )
        for node in nodes
    )


def _ising(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.arange(1 << n, device=device)
    masks = (1 << torch.arange(n, device=device))[:, None]
    z = 1.0 - 2.0 * ((indices & masks) != 0).float()
    return -(z * z.roll(1, 0)).sum(0), indices ^ masks


def _energy(state: torch.Tensor, h: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    diag, flips = h
    psi = state.flatten()
    return torch.vdot(psi, diag * psi - 0.7 * psi[flips].sum(0)).real


def _reference(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = theta.detach().cpu().requires_grad_()
    energy = _energy(_circuit(x).state(), _ising(x.numel() // 2, x.device))
    return energy.detach(), torch.autograd.grad(energy, x)[0]


@torch.enable_grad()
def measure_training(n: int = 10, repeats: int = 12) -> dict[str, Any]:
    device = torch.device("cuda")
    initial = torch.linspace(-0.8, 1.1, 2 * n)
    target = _reference(initial)
    plan = build_local_tensor_network(
        _circuit(initial), device=device, dtype=torch.complex64
    )
    steps = plan.quality_greedy_path()
    h = _ising(n, device)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    start = time.perf_counter()
    graph = capture_training_pair_steps(plan.nodes, plan.output_labels, steps)
    torch.cuda.synchronize()
    setup = 1000 * (time.perf_counter() - start)
    retained = torch.cuda.memory_allocated() - before
    params = {
        mode: initial.to(device).clone().requires_grad_() for mode in ("eager", "graph")
    }
    times: dict[str, list[float]] = {mode: [] for mode in params}
    errors = dict(energy=0.0, gradient=0.0, parameters=0.0)
    for i in range(repeats + 2):
        results = {}
        for mode in (list(params) if i % 2 else list(reversed(params))):
            theta = params[mode]
            torch.cuda.synchronize()
            start = time.perf_counter()
            nodes = _bind(plan.nodes, theta)
            state = (
                graph.run(nodes)
                if mode == "graph"
                else execute_pair_steps(nodes, plan.output_labels, steps)
            )
            loss = _energy(state, h)
            (grad,) = torch.autograd.grad(loss, theta)
            with torch.no_grad():
                theta.add_(grad, alpha=-0.03)
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            if i >= 2:
                times[mode].append(elapsed)
            results[mode] = (loss.detach(), grad, theta.detach())
        if i == 0:
            for actual, expected in zip(results["graph"][:2], target, strict=True):
                torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)
        for key, a, b in zip(errors, results["eager"], results["graph"], strict=True):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
            errors[key] = max(errors[key], (a - b).abs().max().item())
    medians = {mode: statistics.median(samples) for mode, samples in times.items()}
    return dict(
        network="VQE Ising ring",
        qubits=n,
        parameters=2 * n,
        steps=repeats,
        warmup_updates=2,
        initial_energy=target[0].item(),
        last_pre_update_energy=results["graph"][0].item(),
        max_abs_error=errors,
        capture_ms=setup,
        retained_bytes=retained,
        median_step_ms=medians,
        speedup=medians["eager"] / medians["graph"],
    )
