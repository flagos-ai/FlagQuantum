"""100-step validation: manual QNG vs QNGOptimizer vs optimize_hybrid(qng_plan)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from benchmarks.qng_ansatz_suite import AnsatzWorkload
from flagquantum.algorithms.optimization import (
    QNG,
    OptimizationStage,
    QNGOptimizer,
    optimize_hybrid,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("manual", "optimizer", "hybrid"), required=True
    )
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    manifest = json.loads(
        Path("benchmarks/manifests/qng_ansatz_suite_cuda_v1.json").read_text()
    )
    workload = AnsatzWorkload(**manifest["cases"][args.case_index])
    lr, damping = manifest["learning_rate"], manifest["damping"]
    generator = torch.Generator().manual_seed(args.seed)
    dtype = torch.float64 if workload.precision == "complex128" else torch.float32
    initial = (
        manifest["initial_std"]
        * torch.randn(workload.count, generator=generator, dtype=torch.float64)
    ).to(device="cuda", dtype=dtype)
    hamiltonian = torch.as_tensor(
        workload.hamiltonian(),
        device="cuda",
        dtype=torch.complex128 if dtype == torch.float64 else torch.complex64,
    )

    def energy_from_tensor(theta: torch.Tensor) -> torch.Tensor:
        state = workload.state(theta)
        return torch.vdot(state, hamiltonian @ state).real

    def energy_groups(groups) -> torch.Tensor:
        return energy_from_tensor(groups["quantum"])

    torch.cuda.synchronize()
    setup_started = time.perf_counter()
    plan = QNG(workload.circuit, initial, damping=damping, use_cuda_graph=True)
    setup_seconds = time.perf_counter() - setup_started
    torch.cuda.synchronize()
    started = time.perf_counter()
    if args.mode == "manual":
        point = initial.clone()
        history = []
        for _ in range(args.steps):
            leaf = point.detach().clone().requires_grad_(True)
            loss = energy_from_tensor(leaf)
            gradient = torch.autograd.grad(loss, leaf)[0]
            direction = plan.direction(point, gradient).direction
            point = (point - lr * direction).detach()
            history.append(float(energy_from_tensor(point)))
        result_parameters = point
        result_history = history
    elif args.mode == "optimizer":
        optimizer = QNGOptimizer(plan, lr=lr)
        result = optimizer.minimize(energy_from_tensor, initial, steps=args.steps)
        result_parameters = result.parameters
        result_history = list(result.history)
    elif args.mode == "hybrid":
        result = optimize_hybrid(
            energy_groups,
            {"quantum": initial},
            stages=(OptimizationStage("quantum", "qng", steps=args.steps, lr=lr),),
            qng_plan=plan,
        )
        result_parameters = result.parameters["quantum"]
        result_history = list(result.history)
    torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - started
    args.artifact.mkdir(parents=True, exist_ok=True)
    target = args.artifact / f"entry_validation_{args.mode}.json"
    target.write_text(
        json.dumps(
            {
                "mode": args.mode,
                "name": workload.name,
                "seed": args.seed,
                "steps": args.steps,
                "setup_seconds": setup_seconds,
                "elapsed_seconds": elapsed_seconds,
                "final_parameters": result_parameters.detach().cpu().tolist(),
                "history": result_history,
                "final_energy": float(energy_from_tensor(result_parameters)),
                "captured_graph": plan._graph is not None,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"DONE {args.mode}: {elapsed_seconds:.3f}s final {float(energy_from_tensor(result_parameters)):.8g}"
    )


if __name__ == "__main__":
    main()
