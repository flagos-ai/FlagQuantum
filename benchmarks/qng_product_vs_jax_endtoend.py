"""Product QNG vs fully-jitted JAX: end-to-end break-even."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from benchmarks.qng_ansatz_suite import AnsatzWorkload, _make_jax_metric
from benchmarks.qng_product_break_even import _benchmark_case, _trial_parameters


def _timed(function) -> float:
    torch.cuda.synchronize()
    started = time.perf_counter()
    function()
    torch.cuda.synchronize()
    return time.perf_counter() - started


def _benchmark_jax(workload: AnsatzWorkload, seed: int) -> dict[str, Any]:
    parameters = _trial_parameters(workload, seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    metric = _make_jax_metric(workload)
    torch.cuda.synchronize()
    construction_seconds = time.perf_counter() - started
    first_seconds = _timed(lambda: metric(parameters))
    samples = [_timed(lambda: metric(parameters)) for _ in range(20)]
    steady_seconds = statistics.median(samples)
    peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    return {
        "jax_construction_seconds": construction_seconds,
        "jax_first_metric_seconds": first_seconds,
        "jax_steady_seconds": steady_seconds,
        "jax_cuda_peak_allocated_bytes": peak,
    }


def _break_even(triton: dict[str, Any], jax: dict[str, Any]) -> int | None:
    t_construct = triton["construction_seconds"]
    t_first = triton["first_metric_seconds"]
    t_capture = triton["capture_seconds"]
    t_steady = triton["steady_replay_seconds"]
    j_construct = jax["jax_construction_seconds"]
    j_first = jax["jax_first_metric_seconds"]
    j_steady = jax["jax_steady_seconds"]
    for calls in range(1, 1_000_001):
        if calls == 1:
            graph_total = t_construct + t_first
        else:
            graph_total = t_construct + t_first + t_capture + (calls - 2) * t_steady
        jax_total = j_construct + j_first + (calls - 1) * j_steady
        if graph_total <= jax_total:
            return calls
    return None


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
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    entries = protocol["cases"]
    if args.case_index is not None:
        entries = [entries[args.case_index]]
    args.artifact.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in entries:
        workload = AnsatzWorkload(**entry)
        # Measure Triton first, then JAX. Both use fresh-process phase caches.
        triton = _benchmark_case(workload, args.seed)
        jax = _benchmark_jax(workload, args.seed)
        row = {
            "name": workload.name,
            "seed": args.seed,
            "parameters": workload.count,
            "precision": workload.precision,
            **{
                k: triton[k]
                for k in (
                    "construction_seconds",
                    "first_metric_seconds",
                    "capture_seconds",
                    "captured",
                    "steady_replay_seconds",
                    "eager_steady_seconds",
                    "break_even_calls",
                    "cuda_peak_allocated_bytes",
                )
            },
            **jax,
        }
        row["break_even_calls_vs_jax"] = _break_even(triton, jax)
        rows.append(row)
        print(
            f"{workload.name}: triton construct={row['construction_seconds']:.3f}s "
            f"first={row['first_metric_seconds']:.3f}s capture={row['capture_seconds']:.3f}s "
            f"steady={row['steady_replay_seconds'] * 1e3:.2f}ms | "
            f"jax construct={row['jax_construction_seconds']:.3f}s "
            f"first={row['jax_first_metric_seconds']:.3f}s "
            f"steady={row['jax_steady_seconds'] * 1e3:.2f}ms | "
            f"break_even_vs_jax={row['break_even_calls_vs_jax']}",
            flush=True,
        )
        target = (
            args.artifact / f"product_vs_jax_case_{args.case_index:02d}.json"
            if args.case_index is not None
            else args.artifact / "product_vs_jax.json"
        )
        target.write_text(
            json.dumps({"rows": rows, "seed": args.seed}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
