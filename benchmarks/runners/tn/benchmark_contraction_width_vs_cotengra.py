#!/usr/bin/env python3
"""Benchmark FlagQuantum contraction width against cotengra 0.8.3.

Every reference width is produced by the unmodified ``cotengra==0.8.3``
package through:

    ctg.array_contract_tree(
        inputs,
        output=None,
        shapes=shapes,
        optimize="greedy",
    ).contraction_width()

The reference greedy optimizer is pinned to
``cotengra.pathfinders.path_basic.optimize_greedy``. Native widths are
produced by FlagQuantum's ``tensor_contraction_width()`` using read-only
shape metadata only, without allocating real tensor storage.

All workloads pass an exact numeric width parity gate before any timing or
peak-memory measurement. A mismatch exits non-zero without writing JSON or
Markdown. Native always returns ``float``; cotengra 0.8.3 returns an ``int``
for single-leaf networks (raw tensor size) before applying ``log2``. That
documented historical behavior is preserved numerically and the raw return
types are recorded separately rather than treated as a width mismatch.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any

import cotengra as ctg

if ctg.__version__ != "0.8.3":
    raise RuntimeError(
        "contraction-width benchmarks require cotengra==0.8.3; "
        f"found {ctg.__version__!r}"
    )

from cotengra import presets as ctg_presets
from cotengra.pathfinders import path_basic as ctg_path_basic
import torch

from flagquantum.simulation.tensor_network.contraction_width import (
    tensor_contraction_width,
)
from flagquantum.simulation.tensor_network.models import TensorNetworkNode


NATIVE_DESCRIPTION = (
    "FlagQuantum tensor_contraction_width() using native CPU-only planning "
    "and read-only shape metadata, without allocating real tensor storage"
)
REFERENCE_DESCRIPTION = (
    "cotengra 0.8.3 ctg.array_contract_tree(inputs, output=None, "
    "shapes=shapes, optimize='greedy').contraction_width() with greedy "
    "pinned to cotengra.pathfinders.path_basic.optimize_greedy"
)


@dataclass(frozen=True)
class WidthWorkloadSpec:
    name: str
    kind: str
    specification: tuple[
        tuple[tuple[int, ...], tuple[int, ...]],
        ...,
    ]


@dataclass(frozen=True)
class PreparedWidthWorkload:
    spec: WidthWorkloadSpec
    nodes: tuple[TensorNetworkNode, ...]
    parity: dict[str, Any]
    native_call: Callable[[], float]
    reference_call: Callable[[], float]


class _ShapeOnlyTensor:
    """Tensor double exposing only the shape metadata width planning may read."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self._shape = shape

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(
            f"contraction width read unexpected tensor attribute {name!r}"
        )


def _make_chain_spec(
    n_tensors: int,
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    dimensions = {0: 2, 1: 3}
    for index in range(n_tensors - 1):
        dimensions[10 + index] = 2 + (index % 4)
    specification = []
    for index in range(n_tensors):
        left = 0 if index == 0 else 10 + (index - 1)
        right = 1 if index == n_tensors - 1 else 10 + index
        labels = (left, right)
        shape = tuple(dimensions[label] for label in labels)
        specification.append((labels, shape))
    return tuple(specification)


def _make_ring_spec(
    n_tensors: int,
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    dimensions = {
        100 + index: 2 + (index % 4)
        for index in range(n_tensors)
    }
    specification = []
    for index in range(n_tensors):
        left = 100 + index
        right = 100 + ((index + 1) % n_tensors)
        labels = (left, right)
        shape = (dimensions[left], dimensions[right])
        specification.append((labels, shape))
    return tuple(specification)


def _make_grid_spec(
    rows: int,
    cols: int,
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    specification = []
    for row in range(rows):
        for col in range(cols):
            labels: list[int] = []
            if row > 0:
                labels.append(1000 + (row - 1) * cols + col)
            if row < rows - 1:
                labels.append(1000 + row * cols + col)
            if col > 0:
                labels.append(2000 + row * (cols - 1) + (col - 1))
            if col < cols - 1:
                labels.append(2000 + row * (cols - 1) + col)
            physical = 3000 + row * cols + col
            labels.append(physical)
            shape = tuple(
                2 if label == physical else 4
                for label in labels
            )
            specification.append((tuple(labels), shape))
    return tuple(specification)


WORKLOAD_SPECS = (
    WidthWorkloadSpec(
        name="single_leaf_rank3",
        kind="single-leaf",
        specification=(
            ((0, 1, 2), (2, 3, 4)),
        ),
    ),
    WidthWorkloadSpec(
        name="two_leaf_chain",
        kind="two-leaf",
        specification=(
            ((0, 1), (2, 3)),
            ((1, 2), (3, 5)),
        ),
    ),
    WidthWorkloadSpec(
        name="chain_4",
        kind="chain",
        specification=_make_chain_spec(4),
    ),
    WidthWorkloadSpec(
        name="chain_8",
        kind="chain",
        specification=_make_chain_spec(8),
    ),
    WidthWorkloadSpec(
        name="chain_16",
        kind="chain",
        specification=_make_chain_spec(16),
    ),
    WidthWorkloadSpec(
        name="ring_8",
        kind="ring",
        specification=_make_ring_spec(8),
    ),
    WidthWorkloadSpec(
        name="ring_16",
        kind="ring",
        specification=_make_ring_spec(16),
    ),
    WidthWorkloadSpec(
        name="grid_3x3",
        kind="grid",
        specification=_make_grid_spec(3, 3),
    ),
    WidthWorkloadSpec(
        name="grid_4x4",
        kind="grid",
        specification=_make_grid_spec(4, 4),
    ),
    WidthWorkloadSpec(
        name="grid_6x6",
        kind="grid",
        specification=_make_grid_spec(6, 6),
    ),
    WidthWorkloadSpec(
        name="grid_8x8",
        kind="grid",
        specification=_make_grid_spec(8, 8),
    ),
    WidthWorkloadSpec(
        name="repeated_indices_nonbinary",
        kind="repeated-indices",
        specification=(
            ((0, 0, 10), (3, 3, 4)),
            ((10, 10, 11), (4, 4, 5)),
            ((11, 2, 2), (5, 3, 3)),
            ((3, 3), (7, 7)),
            ((3, 10), (7, 4)),
        ),
    ),
    WidthWorkloadSpec(
        name="hyperedge_nonbinary",
        kind="hyperedge",
        specification=(
            ((0, 1, 2, 9), (2, 3, 2, 5)),
            ((1, 3, 9), (3, 4, 5)),
            ((2, 3, 4, 9), (2, 4, 6, 5)),
            ((4, 5, 9), (6, 2, 5)),
        ),
    ),
)


def force_pure_python_reference() -> None:
    """Pin cotengra's greedy preset to its pure-Python implementation."""

    ctg_presets.greedy_optimize._optimize_fn = (
        ctg_path_basic.optimize_greedy
    )
    cache_getter = getattr(
        ctg_path_basic,
        "get_optimize_greedy",
        None,
    )
    cache_clear = getattr(cache_getter, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()

    if (
        ctg_presets.greedy_optimize._optimize_fn
        is not ctg_path_basic.optimize_greedy
    ):
        raise AssertionError(
            "failed to pin cotengra greedy preset to pure Python"
        )
    if getattr(ctg_path_basic, "get_optimize_greedy", None) is not None:
        resolved = ctg_path_basic.get_optimize_greedy(accel=False)
        if resolved is not ctg_path_basic.optimize_greedy:
            raise AssertionError(
                "get_optimize_greedy(accel=False) did not resolve to "
                "pure-Python optimize_greedy"
            )


def make_nodes(
    specification: Sequence[
        tuple[tuple[int, ...], tuple[int, ...]]
    ],
) -> tuple[TensorNetworkNode, ...]:
    return tuple(
        TensorNetworkNode(
            _ShapeOnlyTensor(tuple(int(dim) for dim in shape)),
            tuple(labels),
            f"node-{index}",
        )
        for index, (labels, shape) in enumerate(specification)
    )


def reference_contraction_width(
    nodes: Sequence[TensorNetworkNode],
) -> float | int:
    """Call the unmodified cotengra 0.8.3 width entry point."""

    return ctg.array_contract_tree(
        tuple(tuple(node.labels) for node in nodes),
        output=None,
        shapes=tuple(
            tuple(int(dim) for dim in node.tensor.shape)
            for node in nodes
        ),
        optimize="greedy",
    ).contraction_width()


def check_width_parity(
    spec: WidthWorkloadSpec,
    nodes: tuple[TensorNetworkNode, ...],
) -> dict[str, Any]:
    expected = reference_contraction_width(nodes)
    actual = tensor_contraction_width(nodes)

    if isinstance(expected, bool) or not isinstance(expected, Real):
        raise AssertionError(
            f"{spec.name}: cotengra returned a non-real width {expected!r}"
        )
    if not math.isfinite(float(expected)):
        raise AssertionError(
            f"{spec.name}: cotengra returned a non-finite width {expected!r}"
        )
    if type(actual) is not float:
        raise AssertionError(
            f"{spec.name}: native width must be float, got {type(actual)!r}"
        )
    if not math.isfinite(actual) or actual < 0.0:
        raise AssertionError(
            f"{spec.name}: native width must be finite and nonnegative, "
            f"got {actual!r}"
        )
    if actual != expected:
        raise AssertionError(
            f"{spec.name}: contraction width mismatch:\n"
            f"  native:    {actual!r}\n"
            f"  reference: {expected!r}"
        )

    single_leaf = len(nodes) == 1
    return {
        "passed": True,
        "checked": [
            "cotengra_0_8_3_reference_call",
            "pure_python_greedy_identity",
            "exact_numeric_width",
            "native_return_float",
            "finite_nonnegative_width",
            "read_only_shape_metadata",
        ],
        "native_width": actual,
        "native_width_repr": repr(actual),
        "native_return_type": type(actual).__name__,
        "reference_width": expected,
        "reference_width_repr": repr(expected),
        "reference_return_type": type(expected).__name__,
        "exact_numeric_equal": actual == expected,
        "return_types_equal": type(actual) is type(expected),
        "single_leaf_raw_size_history": single_leaf,
    }


def prepare_workload(spec: WidthWorkloadSpec) -> PreparedWidthWorkload:
    nodes = make_nodes(spec.specification)
    if not all(
        isinstance(node.tensor, _ShapeOnlyTensor)
        for node in nodes
    ):
        raise AssertionError(
            f"{spec.name}: benchmark nodes must use shape-only metadata"
        )
    parity = check_width_parity(spec, nodes)

    def native_call() -> float:
        return tensor_contraction_width(nodes)

    def reference_call() -> float:
        return reference_contraction_width(nodes)

    return PreparedWidthWorkload(
        spec=spec,
        nodes=nodes,
        parity=parity,
        native_call=native_call,
        reference_call=reference_call,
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


def workload_metadata(
    spec: WidthWorkloadSpec,
) -> dict[str, Any]:
    label_counts: dict[int, int] = {}
    label_tensor_counts: dict[int, set[int]] = {}
    has_repeated_label_within_node = False
    for tensor_index, (labels, _) in enumerate(spec.specification):
        local_counts: dict[int, int] = {}
        for label in labels:
            local_counts[label] = local_counts.get(label, 0) + 1
            label_counts[label] = label_counts.get(label, 0) + 1
            label_tensor_counts.setdefault(label, set()).add(
                tensor_index
            )
        if any(count > 1 for count in local_counts.values()):
            has_repeated_label_within_node = True
    return {
        "name": spec.name,
        "kind": spec.kind,
        "n_tensors": len(spec.specification),
        "n_labels": len(label_counts),
        "max_dimension": max(
            (dim for _, shape in spec.specification for dim in shape),
            default=1,
        ),
        "has_repeated_label_within_node": (
            has_repeated_label_within_node
        ),
        "has_hyperedge": any(
            len(tensors) >= 3
            for tensors in label_tensor_counts.values()
        ),
        "tensor_labels": [
            list(labels)
            for labels, _ in spec.specification
        ],
        "tensor_shapes": [
            list(shape)
            for _, shape in spec.specification
        ],
    }


def measure_workload(
    prepared: PreparedWidthWorkload,
    *,
    warmup: int,
    timing_repeats: int,
    memory_repeats: int,
) -> dict[str, Any]:
    native, reference = time_pair(
        prepared.native_call,
        prepared.reference_call,
        warmup=warmup,
        repeats=timing_repeats,
    )
    native_peak, reference_peak = measure_peak_pair(
        prepared.native_call,
        prepared.reference_call,
        warmup=warmup,
        repeats=memory_repeats,
    )
    return {
        **workload_metadata(prepared.spec),
        "parity": prepared.parity,
        "timing_seconds": timing_block(native, reference),
        "peak_memory_bytes": {
            "native": native_peak,
            "reference": reference_peak,
            "native_over_reference": native_peak / reference_peak,
        },
    }


def geometric_mean(values: Sequence[float]) -> float:
    return math.exp(
        sum(math.log(value) for value in values) / len(values)
    )


def format_ratio(value: float) -> str:
    return f"{value:.3f}x"


def render_markdown(results: Mapping[str, Any]) -> str:
    workloads = results["workloads"]
    n_workloads = len(workloads)
    lines = [
        "# FlagQuantum contraction_width vs cotengra 0.8.3 Benchmark",
        "",
        f"Generated: {results['generated_at']}",
        "",
        f"Native path: {results['environment']['native']}.",
        "",
        f"Reference path: {results['environment']['reference']}.",
        "",
        f"Environment: Python {results['environment']['python']}, "
        f"PyTorch {results['environment']['torch']}, "
        f"cotengra {results['environment']['cotengra_version']}, "
        f"platform `{results['environment']['platform']}`.",
        "",
        f"Parity gate: all {n_workloads} workloads were checked before any "
        "timing or peak-memory measurement. Native and reference widths must "
        "be finite, nonnegative, and exactly equal as numbers; native must "
        "return `float`. The reference call is "
        "`ctg.array_contract_tree(inputs, output=None, shapes=shapes, "
        "optimize='greedy').contraction_width()` from cotengra 0.8.3 with "
        "the greedy preset pinned to `path_basic.optimize_greedy`. A mismatch "
        "exits non-zero without writing JSON or Markdown.",
        "",
        "Single-leaf compatibility: cotengra 0.8.3 returns the raw tensor "
        "size (`int`) before `log2`, while native returns the same numeric "
        "value as `float`. The historical raw-size behavior is preserved and "
        "the return types are recorded separately.",
        "",
        f"Timing: `time.perf_counter`, {results['config']['warmup']} warmup + "
        f"{results['config']['timing_repeats']} measured repeats, alternating "
        "native/reference order, GC paused during each call and collected "
        "before/after.",
        "",
        f"Memory: `tracemalloc` peak in a separate interleaved pass, "
        f"{results['config']['memory_repeats']} repeats (median).",
        "",
        "Ratios are `native / reference`; values below 1.000 mean native is "
        "faster or uses less memory.",
        "",
        "All parity checks passed: **"
        f"{'yes' if results['summary']['all_parity_passed'] else 'no'}**",
        "",
        "## Parity And Width",
        "",
        "| Workload | Kind | Tensors | Native width | cotengra width | "
        "Native type | cotengra type | Exact numeric equal | Single-leaf "
        "history | Parity |",
        "| --- | --- | ---: | ---: | ---: | --- | --- | :---: | :---: | "
        ":---: |",
    ]
    for workload in workloads:
        parity = workload["parity"]
        lines.append(
            f"| {workload['name']} | {workload['kind']} | "
            f"{workload['n_tensors']} | "
            f"{parity['native_width_repr']} | "
            f"{parity['reference_width_repr']} | "
            f"`{parity['native_return_type']}` | "
            f"`{parity['reference_return_type']}` | "
            f"{'yes' if parity['exact_numeric_equal'] else 'no'} | "
            f"{'yes' if parity['single_leaf_raw_size_history'] else 'no'} | "
            "PASS |"
        )

    lines.extend(
        [
            "",
            "## Performance",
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
        timing = workload["timing_seconds"]
        memory = workload["peak_memory_bytes"]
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

    summary = results["summary"]
    lines.extend(
        [
            "",
            "## Summary",
            "",
            "- Parity checks passed: "
            f"{summary['parity_passed_count']}/{summary['workload_count']}",
            "- Exact numeric width matches: "
            f"{summary['exact_numeric_match_count']}/"
            f"{summary['workload_count']}",
            "- Native float returns: "
            f"{summary['native_float_return_count']}/"
            f"{summary['workload_count']}",
            "- Documented single-leaf return-type differences (`int` vs "
            "`float`, same numeric value): "
            f"{', '.join(summary['single_leaf_type_differences']) or 'none'}",
            "- Maximum width absolute difference: "
            f"{summary['max_abs_width_diff']:.3e}",
            "- Timing median ratio (geometric mean): "
            f"{format_ratio(summary['timing_median_ratio_geomean'])}",
            "- Timing P95 ratio (geometric mean): "
            f"{format_ratio(summary['timing_p95_ratio_geomean'])}",
            "- Peak memory ratio (geometric mean): "
            f"{format_ratio(summary['memory_ratio_geomean'])}",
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
        / "contraction_width_vs_cotengra_results.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path.cwd()
        / "artifacts"
        / "benchmarks"
        / "tensor_network"
        / "contraction_width_vs_cotengra_results.md",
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

    timing_median_ratios = [
        workload["timing_seconds"]["native_over_reference"]["median"]
        for workload in workloads
    ]
    timing_p95_ratios = [
        workload["timing_seconds"]["native_over_reference"]["p95"]
        for workload in workloads
    ]
    memory_ratios = [
        workload["peak_memory_bytes"]["native_over_reference"]
        for workload in workloads
    ]
    single_leaf_type_differences = [
        workload["name"]
        for workload in workloads
        if workload["parity"]["single_leaf_raw_size_history"]
        and not workload["parity"]["return_types_equal"]
    ]
    numeric_differences = [
        abs(
            workload["parity"]["native_width"]
            - workload["parity"]["reference_width"]
        )
        for workload in workloads
    ]
    results = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cotengra_version": ctg.__version__,
            "native": NATIVE_DESCRIPTION,
            "reference": REFERENCE_DESCRIPTION,
            "native_storage_allocated": False,
        },
        "config": {
            "warmup": args.warmup,
            "timing_repeats": args.timing_repeats,
            "memory_repeats": args.memory_repeats,
            "numeric_comparison": "exact_numeric_equality",
            "native_return_type": "float",
            "reference_optimizer": (
                "cotengra.pathfinders.path_basic.optimize_greedy"
            ),
        },
        "summary": {
            "all_parity_passed": all(
                workload["parity"]["passed"]
                for workload in workloads
            ),
            "workload_count": len(workloads),
            "parity_passed_count": sum(
                1
                for workload in workloads
                if workload["parity"]["passed"]
            ),
            "exact_numeric_match_count": sum(
                1
                for workload in workloads
                if workload["parity"]["exact_numeric_equal"]
            ),
            "native_float_return_count": sum(
                1
                for workload in workloads
                if workload["parity"]["native_return_type"] == "float"
            ),
            "single_leaf_type_differences": (
                single_leaf_type_differences
            ),
            "max_abs_width_diff": max(numeric_differences),
            "timing_median_ratio_geomean": geometric_mean(
                timing_median_ratios
            ),
            "timing_p95_ratio_geomean": geometric_mean(
                timing_p95_ratios
            ),
            "memory_ratio_geomean": geometric_mean(memory_ratios),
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
    args.output_md.write_text(
        render_markdown(results),
        encoding="utf-8",
    )

    print(render_markdown(results))
    print(f"JSON written to {args.output_json}")
    print(f"Markdown written to {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
