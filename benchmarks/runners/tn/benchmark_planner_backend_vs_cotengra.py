#!/usr/bin/env python3
"""Benchmark FlagQuantum native and reference cotengra planning backends.

Seven tensor-network workloads are checked through FlagQuantum's production
``planner_backend`` surface before any timing or peak-memory measurement.
The strict parity gate compares the complete slicing plan, every pair step,
estimated FLOPs, slicing, peak size, RNG state, and real PyTorch outputs and
autograd gradients in float64 and complex128. A mismatch exits non-zero
without writing JSON or Markdown.

Reference plans are produced by the explicit ``planner_backend="reference"``
path, which invokes cotengra 0.8.3. Native plans are produced by the explicit
``planner_backend="native"`` path.
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import math
import platform
import random
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cotengra as ctg

if ctg.__version__ != "0.8.3":
    raise RuntimeError(
        "planner-backend benchmarks require cotengra==0.8.3; "
        f"found {ctg.__version__!r}"
    )

from cotengra import presets as ctg_presets
from cotengra.pathfinders import path_basic as ctg_path_basic
from cotengra.pathfinders import path_greedy as ctg_path_greedy
import torch

from flagquantum.simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkNode,
    TensorNetworkSlicingPlan,
)


NATIVE_BACKEND_DESCRIPTION = (
    "FlagQuantum native CPU-only, Torch-free planning core with metadata-only "
    "canonicalization"
)
REFERENCE_BACKEND_DESCRIPTION = (
    "FlagQuantum planner_backend='reference' invoking cotengra 0.8.3 pure "
    "Python: path_basic.optimize_greedy (use_ssa=True) and serial "
    "HyperOptimizer (accel=False semantics, parallel=False, no worker pool)"
)
NUMERIC_TOLERANCES = {"rtol": 1e-12, "atol": 1e-12}


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    kind: str
    params: dict[str, Any]


@dataclass(frozen=True)
class PreparedWorkload:
    spec: WorkloadSpec
    native_plan: TensorNetworkSlicingPlan
    reference_plan: TensorNetworkSlicingPlan
    parity: dict[str, Any]
    timing_native_call: Callable[[], Any]
    timing_reference_call: Callable[[], Any]
    contraction_native_call: Callable[[], torch.Tensor]
    contraction_reference_call: Callable[[], torch.Tensor]


WORKLOAD_SPECS = (
    WorkloadSpec(
        name="chain_nonsliced",
        kind="chain",
        params={
            "target_peak_elements": 512,
            "max_repeats": 8,
            "methods": ("greedy", "random-greedy"),
            "seed": 3,
        },
    ),
    WorkloadSpec(
        name="chain_sliced_greedy",
        kind="chain",
        params={
            "target_peak_elements": 32,
            "max_repeats": 8,
            "methods": ("greedy",),
            "seed": 3,
        },
    ),
    WorkloadSpec(
        name="chain_target_slices_2",
        kind="chain",
        params={
            "target_peak_elements": 64,
            "max_repeats": 8,
            "methods": ("greedy", "random-greedy"),
            "seed": 3,
            "target_slices": 2,
        },
    ),
    WorkloadSpec(
        name="ring_nonsliced",
        kind="ring",
        params={
            "target_peak_elements": 512,
            "max_repeats": 12,
            "methods": ("greedy", "random-greedy"),
            "seed": 5,
        },
    ),
    WorkloadSpec(
        name="ring_sliced_16",
        kind="ring",
        params={
            "target_peak_elements": 16,
            "max_repeats": 12,
            "methods": ("greedy", "random-greedy"),
            "seed": 5,
        },
    ),
    WorkloadSpec(
        name="triangle_sliced",
        kind="triangle",
        params={
            "target_peak_elements": 64,
            "max_repeats": 4,
            "methods": ("greedy",),
            "seed": 3,
        },
    ),
    WorkloadSpec(
        name="grid_sliced",
        kind="grid",
        params={
            "target_peak_elements": 512,
            "max_repeats": 6,
            "methods": ("greedy", "random-greedy"),
            "seed": 7,
        },
    ),
)


def force_pure_python_reference() -> None:
    """Pin exercised cotengra paths to their pure-Python implementations."""

    reference_ssa_greedy = functools.partial(
        ctg_path_basic.optimize_greedy,
        use_ssa=True,
    )
    ctg_path_greedy.ssa_greedy_optimize = reference_ssa_greedy
    ctg_presets.greedy_optimize._optimize_fn = (
        ctg_path_basic.optimize_greedy
    )
    ctg_presets.optimal_optimize._optimize_fn = (
        ctg_path_basic.optimize_optimal
    )
    ctg_presets.optimal_outer_optimize._optimize_fn = (
        ctg_path_basic.optimize_optimal
    )
    for function_name in ("get_optimize_greedy", "get_optimize_optimal"):
        function = getattr(ctg_path_basic, function_name, None)
        cache_clear = getattr(function, "cache_clear", None)
        if cache_clear is not None:
            cache_clear()

    if not (
        isinstance(ctg_path_greedy.ssa_greedy_optimize, functools.partial)
        and ctg_path_greedy.ssa_greedy_optimize.func
        is ctg_path_basic.optimize_greedy
        and ctg_path_greedy.ssa_greedy_optimize.keywords == {"use_ssa": True}
    ):
        raise AssertionError("failed to pin cotengra to pure-Python greedy")
    if (
        ctg_presets.greedy_optimize._optimize_fn
        is not ctg_path_basic.optimize_greedy
    ):
        raise AssertionError(
            "failed to pin cotengra greedy preset to pure Python"
        )
    if (
        ctg_presets.optimal_optimize._optimize_fn
        is not ctg_path_basic.optimize_optimal
    ):
        raise AssertionError(
            "failed to pin cotengra optimal preset to pure Python"
        )


def network_template(
    kind: str,
) -> tuple[
    tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    tuple[int, ...],
]:
    if kind == "chain":
        return (
            (
                ("a", (2, 8), (0, 10)),
                ("b", (8, 8), (10, 11)),
                ("c", (8, 8), (11, 12)),
                ("d", (8, 8), (12, 13)),
                ("e", (8, 2), (13, 1)),
            ),
            (0, 1),
        )
    if kind == "ring":
        return (
            (
                ("a", (8, 8), (10, 11)),
                ("b", (8, 8), (11, 12)),
                ("c", (8, 8), (12, 13)),
                ("d", (8, 8), (13, 10)),
            ),
            (),
        )
    if kind == "triangle":
        return (
            (
                ("a", (8, 8, 2), (10, 11, 0)),
                ("b", (8, 8, 2), (11, 12, 1)),
                ("c", (8, 8, 2), (12, 10, 2)),
            ),
            (0, 1, 2),
        )
    if kind == "grid":
        nodes: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
        for row in range(3):
            for col in range(3):
                labels: list[int] = []
                if row > 0:
                    labels.append(20 + (row - 1) * 3 + col)
                if row < 2:
                    labels.append(20 + row * 3 + col)
                if col > 0:
                    labels.append(50 + row * 2 + (col - 1))
                if col < 2:
                    labels.append(50 + row * 2 + col)
                physical = 100 + row * 3 + col
                labels.append(physical)
                shape = tuple(
                    2 if label == physical else 4 for label in labels
                )
                nodes.append(
                    (f"n{row}{col}", shape, tuple(labels))
                )
        return tuple(nodes), tuple(range(100, 109))
    raise ValueError(f"unknown network kind {kind!r}")


def make_nodes(
    kind: str,
    *,
    dtype: torch.dtype,
    requires_grad: bool,
    tensor_seed: int,
) -> tuple[tuple[TensorNetworkNode, ...], tuple[int, ...]]:
    template, output = network_template(kind)
    generator = torch.Generator().manual_seed(tensor_seed)
    nodes = []
    for name, shape, labels in template:
        tensor = torch.randn(shape, generator=generator, dtype=dtype)
        if requires_grad:
            tensor.requires_grad_(True)
        nodes.append(TensorNetworkNode(tensor, labels, name))
    return tuple(nodes), output


def make_contract_plan(
    nodes: tuple[TensorNetworkNode, ...],
    output: tuple[int, ...],
) -> TensorNetworkContractionPlan:
    return TensorNetworkContractionPlan(
        n_qubits=0,
        bsz=1,
        nodes=nodes,
        output_labels=output,
        path=(),
    )


def run_plan(
    contract_plan: TensorNetworkContractionPlan,
    *,
    backend: str,
    params: Mapping[str, Any],
) -> TensorNetworkSlicingPlan:
    random.seed(int(params.get("seed", 0)))
    return contract_plan.cotengra_slicing_plan(
        planner_backend=backend,
        **dict(params),
    )


def check_equal(name: str, native: Any, reference: Any) -> None:
    if native != reference:
        raise AssertionError(
            f"{name} mismatch:\n"
            f"  native:    {native!r}\n"
            f"  reference: {reference!r}"
        )


def check_plan_parity(
    name: str,
    native: TensorNetworkSlicingPlan,
    reference: TensorNetworkSlicingPlan,
) -> dict[str, Any]:
    checked: list[str] = []
    check_equal(
        f"{name}: native source",
        native.contraction_path_source,
        "native:planning",
    )
    check_equal(
        f"{name}: reference source",
        reference.contraction_path_source,
        f"cotengra:{ctg.__version__}",
    )
    check_equal(
        f"{name}: pair contraction path",
        native.contraction_path,
        reference.contraction_path,
    )
    checked.append("contraction_path")
    for field in fields(TensorNetworkSlicingPlan):
        if field.name == "contraction_path_source":
            continue
        check_equal(
            f"{name}: plan field {field.name}",
            getattr(native, field.name),
            getattr(reference, field.name),
        )
        checked.append(field.name)
    check_equal(
        f"{name}: complete plan except source",
        replace(
            native,
            contraction_path_source=reference.contraction_path_source,
        ),
        reference,
    )
    checked.append("complete_plan_except_source")
    return {
        "passed": True,
        "checked": checked,
        "native_source": native.contraction_path_source,
        "reference_source": reference.contraction_path_source,
        "summary": plan_summary(native),
    }


def plan_summary(plan: TensorNetworkSlicingPlan) -> dict[str, Any]:
    return {
        "n_steps": len(plan.contraction_path),
        "n_slices": plan.n_slices,
        "slice_shape": plan.slice_shape,
        "sliced_labels": plan.sliced_labels,
        "peak_size": plan.peak_size,
        "target_peak_size": plan.target_peak_size,
        "baseline_estimated_cost": plan.baseline_estimated_cost,
        "total_estimated_cost": plan.total_estimated_cost,
        "recomputation_factor": plan.recomputation_factor,
        "element_size_bytes": plan.element_size_bytes,
        "peak_bytes": plan.peak_bytes,
        "budget_satisfied": plan.budget_satisfied,
        "canonicalize_unit_extent_labels": (
            plan.canonicalize_unit_extent_labels
        ),
    }


def tensor_difference_stats(
    native: torch.Tensor,
    reference: torch.Tensor,
) -> dict[str, float]:
    native_cpu = native.detach().to(device="cpu")
    reference_cpu = reference.detach().to(device="cpu")
    difference = (native_cpu - reference_cpu).abs()
    max_abs = (
        0.0
        if difference.numel() == 0
        else float(difference.max().item())
    )
    difference_norm = (
        0.0
        if difference.numel() == 0
        else float(torch.linalg.vector_norm(difference.reshape(-1)).item())
    )
    reference_norm = (
        0.0
        if reference_cpu.numel() == 0
        else float(
            torch.linalg.vector_norm(reference_cpu.reshape(-1)).item()
        )
    )
    relative_l2 = difference_norm / max(reference_norm, 1e-300)
    return {
        "max_abs": max_abs,
        "relative_l2": relative_l2,
    }


def assert_tensor_close(
    name: str,
    native: torch.Tensor,
    reference: torch.Tensor,
) -> dict[str, float]:
    if not bool(torch.isfinite(native).all()):
        raise AssertionError(f"{name}: native result contains non-finite values")
    if not bool(torch.isfinite(reference).all()):
        raise AssertionError(
            f"{name}: reference result contains non-finite values"
        )
    torch.testing.assert_close(
        native,
        reference,
        rtol=NUMERIC_TOLERANCES["rtol"],
        atol=NUMERIC_TOLERANCES["atol"],
    )
    return tensor_difference_stats(native, reference)


def run_forward_and_backward(
    contract_plan: TensorNetworkContractionPlan,
    nodes: tuple[TensorNetworkNode, ...],
    plan: TensorNetworkSlicingPlan,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    result = contract_plan.contract_slicing_plan(plan)
    weights = torch.arange(
        1,
        result.numel() + 1,
        dtype=torch.float64,
        device=result.device,
    ).reshape(result.shape)
    if dtype.is_complex:
        loss = (result.abs().square() * weights).sum()
    else:
        loss = (result * weights).sum()
    loss.backward()
    gradients = []
    for node in nodes:
        if node.tensor.grad is None:
            raise AssertionError(
                f"missing gradient for tensor {node.name!r}"
            )
        gradients.append(node.tensor.grad.detach().clone())
        node.tensor.grad = None
    return (
        result.detach().clone(),
        loss.detach().clone(),
        tuple(gradients),
    )


def check_numeric_parity(
    name: str,
    dtype: torch.dtype,
    native_plan: TensorNetworkSlicingPlan,
    reference_plan: TensorNetworkSlicingPlan,
    nodes: tuple[TensorNetworkNode, ...],
    contract_plan: TensorNetworkContractionPlan,
) -> dict[str, Any]:
    native_result, native_loss, native_grads = run_forward_and_backward(
        contract_plan,
        nodes,
        native_plan,
        dtype,
    )
    reference_result, reference_loss, reference_grads = (
        run_forward_and_backward(
            contract_plan,
            nodes,
            reference_plan,
            dtype,
        )
    )

    output_stats = assert_tensor_close(
        f"{name}: {dtype} output",
        native_result,
        reference_result,
    )
    loss_stats = assert_tensor_close(
        f"{name}: {dtype} loss",
        native_loss,
        reference_loss,
    )
    if len(native_grads) != len(reference_grads):
        raise AssertionError(f"{name}: gradient count mismatch")

    gradient_rows = []
    max_gradient_abs = 0.0
    max_gradient_relative_l2 = 0.0
    for node, native_grad, reference_grad in zip(
        nodes,
        native_grads,
        reference_grads,
        strict=True,
    ):
        stats = assert_tensor_close(
            f"{name}: {dtype} gradient {node.name!r}",
            native_grad,
            reference_grad,
        )
        max_gradient_abs = max(max_gradient_abs, stats["max_abs"])
        max_gradient_relative_l2 = max(
            max_gradient_relative_l2,
            stats["relative_l2"],
        )
        gradient_rows.append(
            {
                "name": node.name,
                "shape": tuple(int(dim) for dim in native_grad.shape),
                **stats,
            }
        )

    return {
        "passed": True,
        "dtype": str(dtype),
        "output_shape": tuple(int(dim) for dim in native_result.shape),
        "output": output_stats,
        "loss": loss_stats,
        "gradients": {
            "max_abs": max_gradient_abs,
            "max_relative_l2": max_gradient_relative_l2,
            "per_tensor": gradient_rows,
        },
    }


def plan_to_dict(plan: TensorNetworkSlicingPlan) -> dict[str, Any]:
    return asdict(plan)


def jsonable_params(params: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(params)
    methods = result.get("methods")
    if isinstance(methods, tuple):
        result["methods"] = list(methods)
    return result


def prepare_workload(spec: WorkloadSpec) -> PreparedWorkload:
    parity_dtypes = (torch.float64, torch.complex128)
    numeric_results: dict[str, Any] = {}
    float64_native_plan: TensorNetworkSlicingPlan | None = None
    float64_reference_plan: TensorNetworkSlicingPlan | None = None
    plan_rng_checked = False
    plan_rng_state_equal = False

    for dtype_offset, dtype in enumerate(parity_dtypes):
        nodes, output = make_nodes(
            spec.kind,
            dtype=dtype,
            requires_grad=True,
            tensor_seed=1000 + 97 * (WORKLOAD_SPECS.index(spec) + 1) + dtype_offset,
        )
        contract_plan = make_contract_plan(nodes, output)
        native_plan = run_plan(
            contract_plan,
            backend="native",
            params=spec.params,
        )
        native_rng_state = random.getstate()
        reference_plan = run_plan(
            contract_plan,
            backend="reference",
            params=spec.params,
        )
        reference_rng_state = random.getstate()
        if native_rng_state != reference_rng_state:
            raise AssertionError(
                f"{spec.name}: {dtype} RNG state mismatch"
            )
        plan_rng_checked = True
        plan_rng_state_equal = True
        check_plan_parity(spec.name + f" [{dtype}]", native_plan, reference_plan)
        numeric_results[str(dtype)] = check_numeric_parity(
            spec.name,
            dtype,
            native_plan,
            reference_plan,
            nodes,
            contract_plan,
        )
        if dtype is torch.float64:
            float64_native_plan = native_plan
            float64_reference_plan = reference_plan

    if float64_native_plan is None or float64_reference_plan is None:
        raise AssertionError(f"{spec.name}: missing float64 plans")

    execution_nodes, execution_output = make_nodes(
        spec.kind,
        dtype=torch.float64,
        requires_grad=False,
        tensor_seed=1000 + 97 * (WORKLOAD_SPECS.index(spec) + 1),
    )
    execution_contract_plan = make_contract_plan(
        execution_nodes,
        execution_output,
    )
    execution_native_result = execution_contract_plan.contract_slicing_plan(
        float64_native_plan
    )
    execution_reference_result = (
        execution_contract_plan.contract_slicing_plan(
            float64_reference_plan
        )
    )
    assert_tensor_close(
        f"{spec.name}: execution output",
        execution_native_result,
        execution_reference_result,
    )

    def timing_native() -> TensorNetworkSlicingPlan:
        return run_plan(
            execution_contract_plan,
            backend="native",
            params=spec.params,
        )

    def timing_reference() -> TensorNetworkSlicingPlan:
        return run_plan(
            execution_contract_plan,
            backend="reference",
            params=spec.params,
        )

    def contraction_native() -> torch.Tensor:
        return execution_contract_plan.contract_slicing_plan(
            float64_native_plan
        )

    def contraction_reference() -> torch.Tensor:
        return execution_contract_plan.contract_slicing_plan(
            float64_reference_plan
        )

    plan_parity = check_plan_parity(
        spec.name,
        float64_native_plan,
        float64_reference_plan,
    )
    plan_parity["rng_state_checked"] = plan_rng_checked
    plan_parity["rng_state_equal"] = plan_rng_state_equal
    plan_parity["checked"].append("rng_state")

    max_output_abs = max(
        numeric["output"]["max_abs"] for numeric in numeric_results.values()
    )
    max_gradient_abs = max(
        numeric["gradients"]["max_abs"]
        for numeric in numeric_results.values()
    )
    parity = {
        "passed": True,
        "checked": plan_parity["checked"]
        + [
            "pytorch_float64_output",
            "pytorch_float64_loss",
            "pytorch_float64_gradients",
            "pytorch_complex128_output",
            "pytorch_complex128_loss",
            "pytorch_complex128_gradients",
            "execution_output",
        ],
        "plan": plan_parity,
        "numeric": numeric_results,
        "max_output_abs_diff": max_output_abs,
        "max_gradient_abs_diff": max_gradient_abs,
    }
    return PreparedWorkload(
        spec=spec,
        native_plan=float64_native_plan,
        reference_plan=float64_reference_plan,
        parity=parity,
        timing_native_call=timing_native,
        timing_reference_call=timing_reference,
        contraction_native_call=contraction_native,
        contraction_reference_call=contraction_reference,
    )


def percentile(ordered: Sequence[float], fraction: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * fraction
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def summarize_samples(samples: Sequence[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    return {
        "median": statistics.median(samples),
        "p95": percentile(ordered, 0.95),
        "min": ordered[0],
        "max": ordered[-1],
        "mean": statistics.fmean(samples),
        "samples": list(samples),
    }


def time_pair(
    native_call: Callable[[], Any],
    reference_call: Callable[[], Any],
    *,
    warmup: int,
    repeats: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    for _ in range(warmup):
        native_call()
        reference_call()

    native_samples: list[float] = []
    reference_samples: list[float] = []
    for repeat in range(repeats):
        order = [
            ("native", native_call, native_samples),
            ("reference", reference_call, reference_samples),
        ]
        if repeat % 2:
            order.reverse()
        for _, call, samples in order:
            gc.collect()
            was_enabled = gc.isenabled()
            try:
                if was_enabled:
                    gc.disable()
                start = time.perf_counter()
                call()
                elapsed = time.perf_counter() - start
            finally:
                if was_enabled:
                    gc.enable()
                gc.collect()
            samples.append(elapsed)

    return (
        summarize_samples(native_samples),
        summarize_samples(reference_samples),
    )


def measure_peak_pair(
    native_call: Callable[[], Any],
    reference_call: Callable[[], Any],
    *,
    warmup: int,
    repeats: int,
) -> tuple[int, int]:
    for _ in range(warmup):
        native_call()
        reference_call()

    peaks: dict[str, list[int]] = {"native": [], "reference": []}
    for repeat in range(repeats):
        order = [("native", native_call), ("reference", reference_call)]
        if repeat % 2:
            order.reverse()
        for label, call in order:
            gc.collect()
            tracemalloc.start()
            try:
                call()
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            peaks[label].append(int(peak))
    return (
        int(statistics.median(peaks["native"])),
        int(statistics.median(peaks["reference"])),
    )


def timing_block(
    native: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, Any]:
    return {
        "native": native,
        "reference": reference,
        "native_over_reference": {
            "median": native["median"] / reference["median"],
            "p95": native["p95"] / reference["p95"],
        },
    }


def measure_workload(
    prepared: PreparedWorkload,
    *,
    warmup: int,
    timing_repeats: int,
    memory_repeats: int,
) -> dict[str, Any]:
    planning_native, planning_reference = time_pair(
        prepared.timing_native_call,
        prepared.timing_reference_call,
        warmup=warmup,
        repeats=timing_repeats,
    )
    planning_peak_native, planning_peak_reference = measure_peak_pair(
        prepared.timing_native_call,
        prepared.timing_reference_call,
        warmup=warmup,
        repeats=memory_repeats,
    )
    contraction_native, contraction_reference = time_pair(
        prepared.contraction_native_call,
        prepared.contraction_reference_call,
        warmup=warmup,
        repeats=timing_repeats,
    )

    spec = prepared.spec
    template, _ = network_template(spec.kind)
    return {
        "name": spec.name,
        "kind": spec.kind,
        "params": jsonable_params(spec.params),
        "n_tensors": len(template),
        "parity": prepared.parity,
        "native_plan": plan_to_dict(prepared.native_plan),
        "reference_plan": plan_to_dict(prepared.reference_plan),
        "planning_seconds": timing_block(
            planning_native,
            planning_reference,
        ),
        "planning_peak_memory_bytes": {
            "native": planning_peak_native,
            "reference": planning_peak_reference,
            "native_over_reference": (
                planning_peak_native / planning_peak_reference
            ),
        },
        "contraction_seconds": timing_block(
            contraction_native,
            contraction_reference,
        ),
    }


def geometric_mean(values: Sequence[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def format_ratio(value: float) -> str:
    return f"{value:.3f}x"


def render_markdown(results: Mapping[str, Any]) -> str:
    workloads = results["workloads"]
    n_workloads = len(workloads)
    lines = [
        "# FlagQuantum Planner Backends vs cotengra 0.8.3 Benchmark",
        "",
        f"Generated: {results['generated_at']}",
        "",
        f"Native backend: {results['environment']['native_backend']}.",
        "",
        f"Reference backend: "
        f"{results['environment']['reference_backend']}.",
        "",
        f"Environment: Python {results['environment']['python']}, "
        f"PyTorch {results['environment']['torch']}, "
        f"cotengra {results['environment']['cotengra_version']}, "
        f"CUDA available: {results['environment']['cuda_available']}, "
        f"platform `{results['environment']['platform']}`.",
        "",
        f"Parity gate: all {n_workloads} workloads were checked before any "
        "timing or peak-memory measurement. Each check compares the complete "
        "`TensorNetworkSlicingPlan`, every pair contraction step, estimated "
        "FLOPs, slicing, peak size, and RNG state, plus real PyTorch outputs, "
        "losses, and autograd gradients in float64 and complex128. A mismatch "
        "exits non-zero without writing JSON or Markdown.",
        "",
        f"Numeric gate: `torch.testing.assert_close` with "
        f"`rtol={results['config']['rtol']}` and "
        f"`atol={results['config']['atol']}`. Full serialized native and "
        "reference plans are included in the JSON report.",
        "",
        f"Planning timing: `time.perf_counter`, "
        f"{results['config']['warmup']} warmup + "
        f"{results['config']['timing_repeats']} measured repeats, alternating "
        "native/reference order, `random.seed` reset before every call, GC "
        "paused during each call and collected before/after.",
        "",
        f"Planning memory: `tracemalloc` peak in a separate interleaved pass, "
        f"{results['config']['memory_repeats']} repeats (median).",
        "",
        f"Contraction timing: precomputed plans executed on the same "
        "deterministic float64 tensors, forward-only, "
        f"{results['config']['warmup']} warmup + "
        f"{results['config']['timing_repeats']} measured repeats; planning "
        "cost is excluded.",
        "",
        "Ratios are `native / reference`; values below 1.000 mean native is "
        "faster or uses less memory.",
        "",
        "All parity checks passed: **"
        f"{'yes' if results['summary']['all_parity_passed'] else 'no'}**",
        "",
        "## Plan And Precision",
        "",
        "| Workload | Kind | Tensors | Steps | Slices | Sliced labels | "
        "Baseline FLOPs | Planned FLOPs | Peak elements | Output max abs | "
        "Gradient max abs | Parity |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | "
        "---: | ---: | :---: |",
    ]
    for workload in workloads:
        summary = workload["parity"]["plan"]["summary"]
        labels = (
            "none"
            if not summary["sliced_labels"]
            else ", ".join(str(label) for label in summary["sliced_labels"])
        )
        lines.append(
            f"| {workload['name']} | {workload['kind']} | "
            f"{workload['n_tensors']} | {summary['n_steps']} | "
            f"{summary['n_slices']} | {labels} | "
            f"{summary['baseline_estimated_cost']:,} | "
            f"{summary['total_estimated_cost']:,} | "
            f"{summary['peak_size']:,} | "
            f"{workload['parity']['max_output_abs_diff']:.3e} | "
            f"{workload['parity']['max_gradient_abs_diff']:.3e} | PASS |"
        )

    lines.extend(
        [
            "",
            "## Numeric Parity",
            "",
            "| Workload | Dtype | Output max abs | Output rel L2 | "
            "Loss max abs | Gradient max abs | Gradient rel L2 | Parity |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for workload in workloads:
        for numeric in workload["parity"]["numeric"].values():
            lines.append(
                f"| {workload['name']} | {numeric['dtype']} | "
                f"{numeric['output']['max_abs']:.3e} | "
                f"{numeric['output']['relative_l2']:.3e} | "
                f"{numeric['loss']['max_abs']:.3e} | "
                f"{numeric['gradients']['max_abs']:.3e} | "
                f"{numeric['gradients']['max_relative_l2']:.3e} | PASS |"
            )

    lines.extend(
        [
            "",
            "## Planning Performance",
            "",
            "| Workload | Native median (ms) | Reference median (ms) | "
            "Median ratio | Native P95 (ms) | Reference P95 (ms) | "
            "P95 ratio | Native peak (MiB) | Reference peak (MiB) | "
            "Memory ratio |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: |",
        ]
    )
    for workload in workloads:
        timing = workload["planning_seconds"]
        memory = workload["planning_peak_memory_bytes"]
        lines.append(
            f"| {workload['name']} | "
            f"{timing['native']['median'] * 1000.0:.3f} | "
            f"{timing['reference']['median'] * 1000.0:.3f} | "
            f"{format_ratio(timing['native_over_reference']['median'])} | "
            f"{timing['native']['p95'] * 1000.0:.3f} | "
            f"{timing['reference']['p95'] * 1000.0:.3f} | "
            f"{format_ratio(timing['native_over_reference']['p95'])} | "
            f"{memory['native'] / (1024 * 1024):.3f} | "
            f"{memory['reference'] / (1024 * 1024):.3f} | "
            f"{format_ratio(memory['native_over_reference'])} |"
        )

    lines.extend(
        [
            "",
            "## Contraction Execution",
            "",
            "| Workload | Native median (ms) | Reference median (ms) | "
            "Median ratio | Native P95 (ms) | Reference P95 (ms) | "
            "P95 ratio |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for workload in workloads:
        timing = workload["contraction_seconds"]
        lines.append(
            f"| {workload['name']} | "
            f"{timing['native']['median'] * 1000.0:.3f} | "
            f"{timing['reference']['median'] * 1000.0:.3f} | "
            f"{format_ratio(timing['native_over_reference']['median'])} | "
            f"{timing['native']['p95'] * 1000.0:.3f} | "
            f"{timing['reference']['p95'] * 1000.0:.3f} | "
            f"{format_ratio(timing['native_over_reference']['p95'])} |"
        )

    summary = results["summary"]
    lines.extend(
        [
            "",
            "## Summary",
            "",
            "- Planning median ratio (geometric mean): "
            f"{format_ratio(summary['planning_median_ratio_geomean'])}",
            "- Planning P95 ratio (geometric mean): "
            f"{format_ratio(summary['planning_p95_ratio_geomean'])}",
            "- Planning peak memory ratio (geometric mean): "
            f"{format_ratio(summary['planning_memory_ratio_geomean'])}",
            "- Contraction median ratio (geometric mean): "
            f"{format_ratio(summary['contraction_median_ratio_geomean'])}",
            "- Contraction P95 ratio (geometric mean): "
            f"{format_ratio(summary['contraction_p95_ratio_geomean'])}",
            "- Maximum output absolute difference: "
            f"{summary['max_output_abs_diff']:.3e}",
            "- Maximum gradient absolute difference: "
            f"{summary['max_gradient_abs_diff']:.3e}",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing-repeats", type=int, default=9)
    parser.add_argument("--memory-repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path.cwd()
        / "artifacts"
        / "benchmarks"
        / "tensor_network"
        / "planner_backend_vs_cotengra_results.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path.cwd()
        / "artifacts"
        / "benchmarks"
        / "tensor_network"
        / "planner_backend_vs_cotengra_results.md",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.timing_repeats < 1:
        raise ValueError("--timing-repeats must be at least 1")
    if args.memory_repeats < 1:
        raise ValueError("--memory-repeats must be at least 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")

    force_pure_python_reference()
    try:
        prepared_workloads = [
            prepare_workload(spec) for spec in WORKLOAD_SPECS
        ]
    except Exception as error:
        print(
            "Parity validation failed before measurement; no JSON or "
            f"Markdown written: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1

    workloads = [
        measure_workload(
            prepared,
            warmup=args.warmup,
            timing_repeats=args.timing_repeats,
            memory_repeats=args.memory_repeats,
        )
        for prepared in prepared_workloads
    ]

    planning_median_ratios = [
        workload["planning_seconds"]["native_over_reference"]["median"]
        for workload in workloads
    ]
    planning_p95_ratios = [
        workload["planning_seconds"]["native_over_reference"]["p95"]
        for workload in workloads
    ]
    planning_memory_ratios = [
        workload["planning_peak_memory_bytes"]["native_over_reference"]
        for workload in workloads
    ]
    contraction_median_ratios = [
        workload["contraction_seconds"]["native_over_reference"]["median"]
        for workload in workloads
    ]
    contraction_p95_ratios = [
        workload["contraction_seconds"]["native_over_reference"]["p95"]
        for workload in workloads
    ]
    max_output_abs_diff = max(
        workload["parity"]["max_output_abs_diff"]
        for workload in workloads
    )
    max_gradient_abs_diff = max(
        workload["parity"]["max_gradient_abs_diff"]
        for workload in workloads
    )

    results = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "cotengra_version": ctg.__version__,
            "native_backend": NATIVE_BACKEND_DESCRIPTION,
            "reference_backend": REFERENCE_BACKEND_DESCRIPTION,
        },
        "config": {
            "warmup": args.warmup,
            "timing_repeats": args.timing_repeats,
            "memory_repeats": args.memory_repeats,
            "numerical_dtypes": ["torch.float64", "torch.complex128"],
            "rtol": NUMERIC_TOLERANCES["rtol"],
            "atol": NUMERIC_TOLERANCES["atol"],
        },
        "summary": {
            "all_parity_passed": all(
                workload["parity"]["passed"] for workload in workloads
            ),
            "planning_median_ratio_geomean": geometric_mean(
                planning_median_ratios
            ),
            "planning_p95_ratio_geomean": geometric_mean(
                planning_p95_ratios
            ),
            "planning_memory_ratio_geomean": geometric_mean(
                planning_memory_ratios
            ),
            "contraction_median_ratio_geomean": geometric_mean(
                contraction_median_ratios
            ),
            "contraction_p95_ratio_geomean": geometric_mean(
                contraction_p95_ratios
            ),
            "max_output_abs_diff": max_output_abs_diff,
            "max_gradient_abs_diff": max_gradient_abs_diff,
        },
        "workloads": workloads,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(
            results,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    args.output_md.write_text(render_markdown(results), encoding="utf-8")

    print(render_markdown(results))
    print(f"JSON written to {args.output_json}")
    print(f"Markdown written to {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
