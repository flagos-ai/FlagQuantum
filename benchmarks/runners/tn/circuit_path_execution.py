"""Compare numerical contractions of fixed circuit tensors with different paths."""

from __future__ import annotations

import statistics
import time
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import torch

from benchmarks.runners.tn.device_search_budget import _reference
from flagquantum import Circuit
from flagquantum.simulation.tensor_network.device_search import (
    DeviceSearchResult,
    _bond_masks,
    _sparse_edges,
    search_device_trials,
)
from flagquantum.simulation.tensor_network.entrypoints import _amplitude_projection
from flagquantum.simulation.tensor_network.local import build_local_tensor_network
from flagquantum.simulation.tensor_network.models import TensorNetworkContractionPlan
from flagquantum.simulation.tensor_network.path_search import _path_score
from flagquantum.simulation.tensor_network.stages import execute_pair_steps


def _circuit(name: str) -> Circuit:
    circuit = Circuit(16)
    if name == "qaoa":
        # Two rounds of MaxCut on the open 4 by 4 square lattice.
        for q in range(16):
            circuit.h(q)
        for gamma, beta in ((0.45, -0.31), (0.70, -0.54)):
            for i in range(16):
                if i % 4 < 3:
                    circuit.rzz(i, i + 1, theta=gamma)
                if i < 12:
                    circuit.rzz(i, i + 4, theta=gamma)
            for q in range(16):
                circuit.rx(q, theta=beta)
    elif name == "butterfly":
        for layer in range(4):
            stride = 1 << layer
            for q in range(16):
                circuit.ry(q, theta=0.11 * (1 + q) + 0.17 * layer)
            for q in range(16):
                if not q & stride:
                    circuit.cx(q, q + stride)
    else:
        raise ValueError("unknown circuit")
    return circuit


def _workload(
    name: str, amplitude: bool, device: torch.device
) -> tuple[TensorNetworkContractionPlan, torch.Tensor]:
    circuit = _circuit(name)
    oracle = circuit.state().detach().reshape(-1)
    plan = build_local_tensor_network(circuit, device=device, dtype=torch.complex64)
    if amplitude:
        index = 0x529A
        nodes, outputs = _amplitude_projection(plan, index)
        plan = replace(plan, nodes=nodes, output_labels=outputs)
        oracle = oracle[index : index + 1]
    if (
        _bond_masks(plan.nodes, plan.output_labels, _sparse_edges(plan.nodes, device))
        is None
    ):
        raise RuntimeError("circuit cannot use fused generation")
    return plan, oracle.to(device=device, dtype=torch.complex64)


def _select(plan: TensorNetworkContractionPlan, method: str) -> DeviceSearchResult:
    if method == "quality_greedy":
        return DeviceSearchResult(plan.quality_greedy_path(), 1)
    if method == "cotengra":
        return _reference(plan, 0.2, 0)
    if method not in ("fused_33", "fused_200ms"):
        raise ValueError("unknown search method")
    return search_device_trials(
        plan.nodes,
        plan.output_labels,
        device=plan.nodes[0].tensor.device,
        repeats=32 if method == "fused_33" else 1_000_000,
        seed=0,
        max_time=None if method == "fused_33" else 0.2,
    )


def _execute(
    plan: TensorNetworkContractionPlan, result: DeviceSearchResult
) -> torch.Tensor:
    # Include output reordering and conversion to the public flat state layout.
    return execute_pair_steps(plan.nodes, plan.output_labels, result.steps).reshape(-1)


@torch.no_grad()
def measure_circuits(samples: int = 12) -> list[dict[str, Any]]:
    """Measure warmed path reuse, excluding statevector validation and planning."""
    device = torch.device("cuda")
    methods = ["quality_greedy", "fused_33", "fused_200ms"]
    try:
        if version("cotengra") == "0.8.3":
            methods.append("cotengra")
    except PackageNotFoundError:
        pass
    reports = []
    for name, amplitude in (("qaoa", False), ("qaoa", True), ("butterfly", False)):
        plan, oracle = _workload(name, amplitude, device)
        # Compile both baseline and subsequent batch kernels before timing.
        search_device_trials(
            plan.nodes, plan.output_labels, device=device, repeats=1056, seed=0
        )
        if "cotengra" in methods:
            _reference(plan, 0.001, 0)
        paths = {}
        rows = {}
        timings: dict[str, list[float]] = {method: [] for method in methods}
        for method in methods:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            result = _select(plan, method)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            paths[method] = result
            actual = _execute(plan, result)
            torch.testing.assert_close(actual, oracle, atol=2e-6, rtol=2e-5)
            rows[method] = dict(
                search_ms=elapsed,
                trials=result.trials,
                score=_path_score(result.steps),
                max_abs_error=(actual - oracle).abs().max().item(),
                peak_bytes=0,
            )
            del actual
        for repetition in range(samples):
            offset = repetition % len(methods)
            for method in methods[offset:] + methods[:offset]:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                initial = torch.cuda.memory_allocated()
                start = time.perf_counter_ns()
                actual = _execute(plan, paths[method])
                torch.cuda.synchronize()
                timings[method].append((time.perf_counter_ns() - start) / 1e6)
                peak = torch.cuda.max_memory_allocated() - initial
                rows[method]["peak_bytes"] = max(peak, rows[method]["peak_bytes"])
                del actual
        for method, values in timings.items():
            rows[method]["contraction_median_ms"] = statistics.median(values)
            rows[method]["contraction_ms"] = values
        reports.append(
            dict(
                circuit=name,
                qubits=16,
                nodes=len(plan.nodes),
                output="amplitude_0x529a" if amplitude else "state",
                samples=samples,
                methods=rows,
            )
        )
    return reports
