"""Compare Triton CUDA Ising replay with and without diagonal fusion."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from contextlib import ExitStack
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import torch
import triton

import flagquantum as fq
from flagquantum.runtime.execution_plan_contract import plan_program
from flagquantum.simulation.statevector.triton import program as triton_program
from flagquantum.simulation.statevector.triton import schedule as triton_schedule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", type=int, choices=(24, 25, 26, 27), default=24)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument(
        "--layout", choices=("ring", "grid", "alternating"), default="ring"
    )
    parser.add_argument("--compare-search", action="store_true")
    args = parser.parse_args()
    if args.depth < 1:
        parser.error("--depth must be positive")
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")

    circuit = fq.Circuit(args.qubits, dtype=torch.complex64)
    for qubit in range(args.qubits):
        circuit.h(qubit)
    for layer in range(args.depth):
        if args.layout == "grid":
            pairs = [
                (q, q + stride)
                for stride in (1, 5)
                for q in range(args.qubits - stride)
            ]
        else:
            stride = 5 if args.layout == "alternating" and layer % 2 else 1
            pairs = [(q, (q + stride) % args.qubits) for q in range(args.qubits)]
        for first, second in pairs:
            circuit.rzz(first, second, 0.18 + layer * 0.013)
        for qubit in range(args.qubits):
            circuit.rx(qubit, 0.47 + layer * 0.011)

    plan = fq.plan(
        circuit, options=fq.ExecutionOptions(backend="triton", device="cuda")
    )
    instructions = plan_program(plan).instructions
    qubits = tuple(instruction.wires for instruction in instructions)
    names = triton_schedule.matrix_program_gate_names(instructions)
    threshold = triton_schedule._MIN_CUDA_QUBITS_FOR_DIAGONAL_FUSION
    select = triton_schedule._select_matrix_schedule
    samples: dict[bool, list[float]] = {False: [], True: []}

    def replay(enabled: bool) -> torch.Tensor:
        if args.compare_search:

            def select_mode(
                *args: Any, **kwargs: Any
            ) -> triton_schedule._MatrixSchedule:
                return select(*args, **{**kwargs, "search": enabled})

            with patch.object(triton_schedule, "_select_matrix_schedule", select_mode):
                return fq.run(plan).statevector()
        with patch.object(
            triton_schedule,
            "_MIN_CUDA_QUBITS_FOR_DIAGONAL_FUSION",
            threshold if enabled else args.qubits + 1,
        ):
            return fq.run(plan).statevector()

    counts = {}
    schedule_ms = {}
    with torch.no_grad():
        outputs = []
        for enabled in (False, True):
            key = "optimized" if enabled else "baseline"
            counts[key] = 0

            def count_calls(
                launch: Callable[..., torch.Tensor], mode: str
            ) -> Callable[..., torch.Tensor]:
                def counted(*args: Any, **kwargs: Any) -> torch.Tensor:
                    counts[mode] += 1
                    return launch(*args, **kwargs)

                return counted

            with ExitStack() as stack:
                for name in (
                    "_launch",
                    "_launch_diagonal_region",
                    "_launch_rz_cx_ry_cx",
                    "_launch_cx_region",
                    "_launch_two_local_matrices",
                ):
                    stack.enter_context(
                        patch.object(
                            triton_program,
                            name,
                            count_calls(getattr(triton_program, name), key),
                        )
                    )
                outputs.append(replay(enabled))
            if args.compare_search:
                triton_schedule._search_diagonal_schedule.cache_clear()
                started = perf_counter()
                select(
                    qubits,
                    names,
                    n_qubits=args.qubits,
                    cuda=True,
                    gradients=False,
                    search=enabled,
                )
                schedule_ms[key] = 1000 * (perf_counter() - started)
        torch.testing.assert_close(*outputs, atol=2e-5, rtol=2e-5)
        del outputs
        for iteration in range(args.repeats):
            for enabled in (bool(iteration % 2), not bool(iteration % 2)):
                torch.cuda.synchronize()
                started = perf_counter()
                replay(enabled)
                torch.cuda.synchronize()
                samples[enabled].append(1000 * (perf_counter() - started))

    baseline, fused = median(samples[False]), median(samples[True])
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "triton": triton.__version__,
                "qubits": args.qubits,
                "repeats": args.repeats,
                "depth": args.depth,
                "layout": args.layout,
                "instructions": len(instructions),
                "statevector_launches": counts,
                "cold_schedule_ms": schedule_ms,
                "comparison": (
                    "search_vs_greedy" if args.compare_search else "fusion_vs_unfused"
                ),
                "baseline_ms": baseline,
                "fused_ms": fused,
                "speedup": baseline / fused,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
