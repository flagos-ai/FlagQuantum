"""Full QNG optimizer-step comparison: product graph/eager Triton vs JAX full-jit."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmarks.qng_ansatz_suite import AnsatzWorkload, _make_jax_metric
from flagquantum.algorithms.optimization import QNG


def _initial_parameters(
    workload: AnsatzWorkload, seed: int, std: float
) -> torch.Tensor:
    dtype = torch.float64 if workload.precision == "complex128" else torch.float32
    generator = torch.Generator().manual_seed(seed)
    value = std * torch.randn(workload.count, generator=generator, dtype=torch.float64)
    return value.to(device=workload.device, dtype=dtype).clone().requires_grad_()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("benchmarks/manifests/qng_ansatz_suite_cuda_v1.json"),
    )
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--method", choices=("graph", "eager", "jax"), required=True)
    parser.add_argument("--case-index", type=int, required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--jax-cache-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.jax_cache_dir is not None:
        args.jax_cache_dir.mkdir(parents=True, exist_ok=True)
        import jax

        jax.config.update("jax_compilation_cache_dir", str(args.jax_cache_dir))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    manifest = json.loads(args.protocol.read_text())
    workload = AnsatzWorkload(**manifest["cases"][args.case_index])
    damping, lr = manifest["damping"], manifest["learning_rate"]
    parameters = _initial_parameters(workload, args.seed, manifest["initial_std"])
    state_dtype = (
        torch.complex128 if workload.precision == "complex128" else torch.complex64
    )
    hamiltonian = torch.as_tensor(
        workload.hamiltonian(), device=workload.device, dtype=state_dtype
    )
    exact = float(np.linalg.eigvalsh(workload.hamiltonian())[0])
    eye = torch.eye(
        workload.count,
        dtype=torch.float64 if workload.precision == "complex128" else torch.float32,
        device=workload.device,
    )

    def sync() -> None:
        torch.cuda.synchronize()

    sync()
    torch.cuda.reset_peak_memory_stats()
    setup_started = time.perf_counter()
    if args.method in ("graph", "eager"):
        plan = QNG(
            workload.circuit,
            parameters,
            damping=damping,
            use_cuda_graph=args.method == "graph",
        )
        metric_function = None
    else:
        plan = None
        metric_function = _make_jax_metric(workload)
    setup_seconds = time.perf_counter() - setup_started

    def energy() -> torch.Tensor:
        state = workload.state(parameters)
        return torch.vdot(state, hamiltonian @ state).real

    def solve_from_metric(metric: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
        return torch.linalg.solve(
            metric.reshape(workload.count, workload.count) + damping * eye, gradient
        ).to(device=gradient.device, dtype=gradient.dtype)

    def geometry_apply(gradient: torch.Tensor) -> torch.Tensor:
        if args.method in ("graph", "eager"):
            assert plan is not None
            return plan.direction(parameters, gradient).direction
        assert metric_function is not None
        metric = metric_function(parameters)
        return solve_from_metric(metric, gradient)

    sync()
    initial_energy = float(energy())
    trace: list[dict[str, Any]] = []
    elapsed_optimizer = 0.0
    elapsed_total = 0.0
    target_time = None
    target_step = None
    target = manifest["target_relative_energy_error"]
    for step in range(1, args.steps + 1):
        step_started = time.perf_counter()
        gradient_started = time.perf_counter()
        gradient = torch.autograd.grad(energy(), parameters)[0]
        sync()
        gradient_seconds = time.perf_counter() - gradient_started

        geometry_started = time.perf_counter()
        direction = geometry_apply(gradient)
        sync()
        geometry_seconds = time.perf_counter() - geometry_started

        with torch.no_grad():
            parameters.add_(-lr * direction)
        sync()
        step_seconds = time.perf_counter() - step_started

        validation_started = time.perf_counter()
        with torch.no_grad():
            value = float(energy())
        sync()
        validation_seconds = time.perf_counter() - validation_started
        elapsed_optimizer += step_seconds
        elapsed_total += step_seconds + validation_seconds
        error = abs(value - exact) / abs(exact)
        if target_time is None and error <= target:
            target_step = step
            target_time = elapsed_total
        trace.append(
            {
                "step": step,
                "elapsed_optimizer_seconds": elapsed_optimizer,
                "elapsed_total_seconds": elapsed_total,
                "step_seconds": step_seconds,
                "gradient_seconds": gradient_seconds,
                "geometry_seconds": geometry_seconds,
                "validation_seconds": validation_seconds,
                "energy": value,
                "relative_energy_error": error,
            }
        )
        print(
            json.dumps(
                {"method": args.method, "seed": args.seed, "step": step, "error": error}
            ),
            flush=True,
        )
    row = {
        "name": workload.name,
        "method": args.method,
        "seed": args.seed,
        "steps": args.steps,
        "setup_seconds": setup_seconds,
        "initial_energy": initial_energy,
        "exact_ground_energy": exact,
        "final_energy": trace[-1]["energy"],
        "final_relative_energy_error": trace[-1]["relative_energy_error"],
        "elapsed_optimizer_seconds": elapsed_optimizer,
        "elapsed_total_seconds": elapsed_total,
        "time_to_target_seconds": target_time,
        "time_to_target_step": target_step,
        "target_relative_energy_error": target,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "trace": trace,
    }
    args.artifact.mkdir(parents=True, exist_ok=True)
    target_file = (
        args.artifact
        / f"full_step_case_{args.case_index:02d}_{args.method}_seed{args.seed}.json"
    )
    target_file.write_text(json.dumps(row, indent=2) + "\n")
    print(
        f"DONE {workload.name} {args.method}: final_err={row['final_relative_energy_error']:.6g} "
        f"opt={elapsed_optimizer:.3f}s total={elapsed_total:.3f}s "
        f"target_step={target_step}",
        flush=True,
    )


if __name__ == "__main__":
    main()
