"""Benchmark the productized QNG plan, including its cache costs."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from benchmarks.qng_ansatz_suite import AnsatzWorkload
from flagquantum.algorithms.optimization import QNG


def _trial_parameters(workload: AnsatzWorkload, seed: int) -> torch.Tensor:
    dtype = torch.float64 if workload.precision == "complex128" else torch.float32
    return 0.02 * torch.randn(
        workload.count,
        generator=torch.Generator().manual_seed(seed),
        dtype=torch.float64,
    ).to(device="cuda", dtype=dtype)


def _benchmark_case(workload: AnsatzWorkload, seed: int) -> dict[str, Any]:
    parameters = _trial_parameters(workload, seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    plan = QNG(workload.circuit, parameters, damping=1e-3)
    torch.cuda.synchronize()
    construction_seconds = time.perf_counter() - started

    started = time.perf_counter()
    plan.metric(parameters)
    torch.cuda.synchronize()
    first_seconds = time.perf_counter() - started

    started = time.perf_counter()
    plan.metric(parameters)
    torch.cuda.synchronize()
    capture_seconds = time.perf_counter() - started
    captured = plan._graph is not None

    steady = []
    for _ in range(20):
        started = time.perf_counter()
        plan.metric(parameters)
        torch.cuda.synchronize()
        steady.append(time.perf_counter() - started)
    steady_seconds = statistics.median(steady)

    plan._use_cuda_graph = False
    eager = []
    for _ in range(20):
        started = time.perf_counter()
        plan.metric(parameters)
        torch.cuda.synchronize()
        eager.append(time.perf_counter() - started)
    eager_seconds = statistics.median(eager)

    break_even = None
    if captured and eager_seconds > steady_seconds:
        for calls in range(2, 10001):
            graph_total = first_seconds + capture_seconds + (calls - 2) * steady_seconds
            eager_total = first_seconds + (calls - 1) * eager_seconds
            if graph_total <= eager_total:
                break_even = calls
                break

    return {
        "name": workload.name,
        "seed": seed,
        "parameters": workload.count,
        "precision": workload.precision,
        "construction_seconds": construction_seconds,
        "first_metric_seconds": first_seconds,
        "capture_seconds": capture_seconds,
        "captured": captured,
        "steady_replay_seconds": steady_seconds,
        "eager_steady_seconds": eager_seconds,
        "break_even_calls": break_even,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("benchmarks/manifests/qng_ansatz_suite_cuda_v1.json"),
    )
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--case-index", type=int, default=None)
    parser.add_argument(
        "--jax-comparison",
        type=Path,
        default=Path(
            "artifacts/validation/qng_jax_fulljit_fair_cuda_20261226/comparison.json"
        ),
    )
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    jax_rows: dict[str, float] = {}
    if args.jax_comparison.exists():
        jax_rows = {
            row["name"]: row["jax_metric_ms"] * 1e-3
            for row in json.loads(args.jax_comparison.read_text())["rows"]
        }
    args.artifact.mkdir(parents=True, exist_ok=True)
    entries = protocol["cases"]
    if args.case_index is not None:
        entries = [entries[args.case_index]]
    rows = []
    for entry in entries:
        workload = AnsatzWorkload(**entry)
        row = _benchmark_case(workload, args.seed)
        row["jax_fulljit_metric_seconds"] = jax_rows.get(workload.name)
        rows.append(row)
        print(
            f"{workload.name}: construct={row['construction_seconds']:.3f}s "
            f"first={row['first_metric_seconds']:.3f}s "
            f"capture={row['capture_seconds']:.3f}s "
            f"steady={row['steady_replay_seconds'] * 1e3:.2f}ms "
            f"eager={row['eager_steady_seconds'] * 1e3:.2f}ms "
            f"break_even={row['break_even_calls']}",
            flush=True,
        )
        target = (
            args.artifact / f"product_break_even_case_{args.case_index:02d}.json"
            if args.case_index is not None
            else args.artifact / "product_break_even.json"
        )
        target.write_text(
            json.dumps({"rows": rows, "seed": args.seed}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
