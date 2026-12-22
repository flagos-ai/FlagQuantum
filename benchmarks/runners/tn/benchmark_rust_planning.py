"""Paired CPU timings for optional Rust planning, gated on exact Python parity."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

from flagquantum.simulation.tensor_network.planning import (
    ContractionTree,
    HyperGraph,
    _accelerate,
    optimize_greedy,
)


def grid(side: int) -> tuple[list[tuple[int, ...]], dict[int, int]]:
    """Closed square grid with dimension two on each bond."""
    terms: list[list[int]] = [[] for _ in range(side**2)]
    dims = {}
    for i, term in enumerate(terms):
        for neighbor in (i + 1, i + side):
            if neighbor >= len(terms) or (neighbor == i + 1 and neighbor % side == 0):
                continue
            label = len(dims)
            dims[label] = 2
            term.append(label)
            terms[neighbor].append(label)
    return [tuple(term) for term in terms], dims


def workloads(side: int) -> dict[str, Callable[[], Any]]:
    terms, dims = grid(side)
    graph = HyperGraph(terms, (), dims)

    def greedy() -> Any:
        return optimize_greedy(terms, (), dims, use_ssa=True)

    with patch.object(_accelerate, "kernels", None):
        tree = ContractionTree.from_ssa_path(terms, (), dims, greedy())
        tree.contract_stats()

    def slicing() -> tuple[tuple[int, ...], int, int]:
        trial = tree.copy()
        if not _accelerate.slice_default(
            trial, dims, (), tree.max_size(), 256, "write"
        ):
            trial.slice_(
                target_slices=256,
                allow_outer=False,
                minimize="write",
                max_repeats=1,
                seed=0,
                temperature=0.0,
            )
        return tuple(trial.sliced_inds), trial.total_flops(), trial.max_size()

    return {
        "greedy_path": greedy,
        "distances": graph.all_shortest_distances,
        "slice_indices": slicing,
    }


def full_plan(side: int) -> Callable[[], Any]:
    """Include metadata normalization, tree accounting, slicing and pair steps."""
    import torch

    from flagquantum.simulation.tensor_network.models import (
        TensorNetworkContractionPlan,
        TensorNetworkNode,
    )

    terms, dims = grid(side)
    nodes = tuple(
        TensorNetworkNode(
            torch.empty(tuple(dims[x] for x in term), device="meta"), term, str(i)
        )
        for i, term in enumerate(terms)
    )
    plan = TensorNetworkContractionPlan(0, 1, nodes, (), ())

    def plan_grid() -> Any:
        return plan.cotengra_slicing_plan(
            target_peak_elements=65536, target_slices=256, planner_backend="native"
        )

    return plan_grid


def measure(repeats: int) -> dict[str, Any]:
    extension = _accelerate.kernels
    if extension is None:
        raise RuntimeError("Build and enable the optional TN Rust extension first")
    cases = []
    for side in (6, 10, 14):
        for name, run in workloads(side).items():
            with patch.object(_accelerate, "kernels", None):
                expected = run()
            with patch.object(
                extension, name, wraps=getattr(extension, name)
            ) as kernel:
                actual = run()
                kernel.assert_called_once()
            if getattr(extension, name)(*kernel.call_args.args) is None:
                raise AssertionError(f"Rust declined {name} on {side}x{side}")
            if actual != expected:
                raise AssertionError(f"parity failed for {name} on {side}x{side}")
            cases.append((side, name, run))

        plan_grid = full_plan(side)
        with patch.object(_accelerate, "kernels", None):
            expected = plan_grid()
        if plan_grid() != expected:
            raise AssertionError(f"full plan mismatch on {side}x{side}")
        cases.append((side, "full_plan", plan_grid))

    results = []
    for side, name, run in cases:
        samples: dict[str, list[int]] = {"python": [], "rust": []}
        for i in range(repeats):
            for engine in (("python", "rust") if i % 2 == 0 else ("rust", "python")):
                with patch.object(
                    _accelerate, "kernels", extension if engine == "rust" else None
                ):
                    start = time.perf_counter_ns()
                    run()
                    samples[engine].append(time.perf_counter_ns() - start)
        median = {k: statistics.median(v) for k, v in samples.items()}
        results.append(
            {
                "side": side,
                "kernel": name,
                "median_ns": median,
                "samples_ns": samples,
                "python_over_rust": median["python"] / median["rust"],
            }
        )
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "repeats": repeats,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    report = measure(args.repeats)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in report["results"]:
        print(row["side"], row["kernel"], round(row["python_over_rust"], 3))
