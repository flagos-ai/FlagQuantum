#!/usr/bin/env python3
"""Measure one synchronized distributed statevector forward-AD engine.

This benchmark is intended for a multi-rank ``torch.distributed.run`` launch with
one CUDA device per rank. It records the full JVP latency distribution, verifies
that the selected native or adjoint engine actually executed, and can compare
the distributed values against a dense single-rank reference on rank zero.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.statevector import forward_tangent, reverse_adjoint
from flagquantum.runtime.executors.statevector import reverse as reverse_module
from flagquantum.runtime.executors.statevector.reverse import (
    StatevectorCheckpointPolicy,
    execute_torch_distributed_statevector_reverse,
)

SCHEMA = "flagquantum.statevector.forward_tangent_engine_benchmark.v1"
OBSERVABLE_TERMS = ((0.7, (-1,)), (-0.3, (0, -1)), (0.2, (1,)))


def _positive_indices(
    n_wires: int, layers: int, kind: str
) -> list[tuple[int, int, int]]:
    gates: list[tuple[int, int, int]] = []
    index = 0
    if kind == "hardware-efficient":
        for _ in range(layers):
            for wire in range(n_wires):
                gates.append((0, wire, index))
                index += 1
                gates.append((1, wire, index))
                index += 1
            for wire in range(0, n_wires - 1, 2):
                gates.append((2, wire, -1))
            for wire in range(1, n_wires - 1, 2):
                gates.append((2, wire, -1))
        return gates
    if kind == "hva":
        for _ in range(layers):
            for wire in range(n_wires):
                gates.append((0, wire, index))
                index += 1
            for wire in range(n_wires - 1):
                gates.append((1, wire, index))
                index += 1
        return gates
    raise ValueError(f"unknown circuit kind: {kind}")


def _parameter_count(n_wires: int, layers: int, kind: str) -> int:
    return max(index for _, _, index in _positive_indices(n_wires, layers, kind)) + 1


def _build_circuit(
    values: torch.Tensor,
    *,
    n_wires: int,
    layers: int,
    kind: str,
    state_dtype: torch.dtype,
    device: torch.device,
) -> fq.Circuit:
    circuit = fq.Circuit(n_wires, device=device, dtype=state_dtype)
    for opcode, wire, index in _positive_indices(n_wires, layers, kind):
        if opcode == 2:
            circuit.cx(wire, wire + 1)
        elif opcode == 0:
            circuit.ry(wire, values[index])
        else:
            if kind == "hva":
                circuit.rzz(wire, wire + 1, values[index])
            else:
                circuit.rx(wire, values[index])
    return circuit


def _tangent_vector(count: int, pattern: str, device: torch.device) -> torch.Tensor:
    if pattern == "zero":
        return torch.zeros(count, dtype=torch.float64, device=device)
    positions = torch.arange(count, dtype=torch.float64, device=device)
    values = ((positions % 7.0) + 1.0) / 7.0
    values = torch.where(positions.to(torch.int64) % 2 == 0, values, -values)
    if pattern == "sparse":
        sparse = torch.zeros_like(values)
        for index, value in ((0, 0.73), (count // 2, -0.41), (count - 1, 0.29)):
            sparse[index] = value
        values = sparse
    elif pattern != "all":
        raise ValueError(f"unknown tangent pattern: {pattern}")
    return values


def _measure_once(
    expectation: Any,
    parameters: torch.Tensor,
    tangent: torch.Tensor,
    device: torch.device,
) -> tuple[float, float, float]:
    torch.cuda.synchronize(device)
    dist.barrier()
    torch.cuda.synchronize(device)
    start = time.perf_counter_ns()
    jvp_result = torch.func.jvp(expectation, (parameters,), (tangent,))
    primal = jvp_result[0]
    actual = jvp_result[1]
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter_ns() - start
    global_elapsed = torch.tensor([float(elapsed)], dtype=torch.float64, device=device)
    dist.all_reduce(global_elapsed, op=dist.ReduceOp.MAX)
    dist.barrier()
    return (
        float(global_elapsed.item()),
        float(primal.detach().cpu()),
        float(actual.detach().cpu()),
    )


def _exercise_route(
    expectation: Any,
    parameters: torch.Tensor,
    tangent: torch.Tensor,
    engine: str,
) -> dict[str, Any]:
    original_native = (
        reverse_module.execute_torch_distributed_statevector_forward_tangent
    )
    original_reverse_forward = reverse_module.execute_torch_distributed_statevector
    original_tangent_forward = forward_tangent.execute_torch_distributed_statevector
    original_adjoint = reverse_adjoint._explicit_sharded_adjoint
    seen = {"native": 0, "adjoint": 0}
    forward_executions: list[dict[str, Any]] = []
    adjoint_sweeps: list[dict[str, int]] = []

    def native_wrapper(*args: Any, **kwargs: Any) -> torch.Tensor:
        seen["native"] += 1
        return original_native(*args, **kwargs)

    def reverse_forward_wrapper(*args: Any, **kwargs: Any) -> Any:
        result = original_reverse_forward(*args, **kwargs)
        forward_executions.append(result.summary())
        return result

    def tangent_forward_wrapper(*args: Any, **kwargs: Any) -> Any:
        result = original_tangent_forward(*args, **kwargs)
        forward_executions.append(result.summary())
        return result

    def adjoint_wrapper(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        seen["adjoint"] += 1
        evidence = kwargs["evidence"]
        result = original_adjoint(*args, **kwargs)
        adjoint_sweeps.append(
            {
                "communication_count": int(evidence.communication_count),
                "communication_bytes": int(evidence.communication_bytes),
                "intra_node_communication_count": int(
                    evidence.intra_node_communication_count
                ),
                "intra_node_communication_bytes": int(
                    evidence.intra_node_communication_bytes
                ),
                "inter_node_communication_count": int(
                    evidence.inter_node_communication_count
                ),
                "inter_node_communication_bytes": int(
                    evidence.inter_node_communication_bytes
                ),
            }
        )
        return result

    reverse_module.execute_torch_distributed_statevector_forward_tangent = (
        native_wrapper
    )
    reverse_module.execute_torch_distributed_statevector = reverse_forward_wrapper
    forward_tangent.execute_torch_distributed_statevector = tangent_forward_wrapper
    reverse_adjoint._explicit_sharded_adjoint = adjoint_wrapper
    try:
        torch.func.jvp(expectation, (parameters,), (tangent,))
        torch.cuda.synchronize(parameters.device)
        dist.barrier()
    finally:
        reverse_module.execute_torch_distributed_statevector_forward_tangent = (
            original_native
        )
        reverse_module.execute_torch_distributed_statevector = original_reverse_forward
        forward_tangent.execute_torch_distributed_statevector = original_tangent_forward
        reverse_adjoint._explicit_sharded_adjoint = original_adjoint
    if engine == "native":
        if seen["native"] < 1 or seen["adjoint"] != 0:
            raise RuntimeError(f"native route mismatch: {seen}")
    elif seen["adjoint"] < 1 or seen["native"] != 0:
        raise RuntimeError(f"adjoint route mismatch: {seen}")
    return {
        "counts": seen,
        "forward_executions": forward_executions,
        "adjoint_sweeps": adjoint_sweeps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("native", "adjoint"), required=True)
    parser.add_argument(
        "--circuit",
        choices=("hardware-efficient", "hva"),
        default="hardware-efficient",
    )
    parser.add_argument("--n-wires", type=int, default=16)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument(
        "--tangent-pattern", choices=("all", "sparse", "zero"), default="all"
    )
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--verify-dense", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.n_wires < 3 or args.layers < 1 or args.warmups < 0 or args.repeats < 1:
        raise ValueError("invalid benchmark parameters")

    os.environ["FQ_STATEVECTOR_FORWARD_TANGENT_ENGINE"] = args.engine
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    node_rank = int(os.environ.get("GROUP_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()

    try:
        real_dtype = torch.float64 if args.dtype == "float64" else torch.float32
        state_dtype = torch.complex128 if args.dtype == "float64" else torch.complex64
        count = _parameter_count(args.n_wires, args.layers, args.circuit)
        positions = torch.arange(count, dtype=real_dtype, device=device)
        parameters = 0.19 + 0.61 * torch.sin(positions * 0.73 + 0.11)
        tangent = _tangent_vector(count, args.tangent_pattern, device).to(
            dtype=real_dtype
        )
        active_parameters = int(torch.count_nonzero(tangent).item())

        def circuit(values: torch.Tensor) -> fq.Circuit:
            return _build_circuit(
                values,
                n_wires=args.n_wires,
                layers=args.layers,
                kind=args.circuit,
                state_dtype=state_dtype,
                device=device,
            )

        fixed_terms = tuple(
            (coefficient, tuple(args.n_wires - 1 if q == -1 else q for q in qubits))
            for coefficient, qubits in OBSERVABLE_TERMS
        )

        def expectation(values: torch.Tensor) -> torch.Tensor:
            return execute_torch_distributed_statevector_reverse(
                circuit(values),
                observable_terms=fixed_terms,
                checkpoint_policy=StatevectorCheckpointPolicy(
                    strategy="interval", interval=2
                ),
                device=device,
            ).value

        route_measurement = _exercise_route(
            expectation, parameters, tangent, args.engine
        )
        for _ in range(args.warmups):
            torch.func.jvp(expectation, (parameters,), (tangent,))
            torch.cuda.synchronize(device)
            dist.barrier()
        torch.cuda.synchronize(device)
        dist.barrier()
        torch.cuda.reset_peak_memory_stats(device)
        samples: list[float] = []
        final_primal = 0.0
        final_tangent = 0.0
        for _ in range(args.repeats):
            elapsed_ns, final_primal, final_tangent = _measure_once(
                expectation, parameters, tangent, device
            )
            samples.append(elapsed_ns / 1e6)
        peak_memory = int(torch.cuda.max_memory_allocated(device))

        dense = None
        if args.verify_dense:
            if args.n_wires > 18:
                raise ValueError("--verify-dense is limited to n_wires <= 18")
            if rank == 0:

                def dense_expectation(values: torch.Tensor) -> torch.Tensor:
                    prepared = circuit(values)
                    return (
                        0.7 * prepared.expectation_z(args.n_wires - 1)
                        - 0.3 * prepared.expectation_ps(z=(0, args.n_wires - 1))
                        + 0.2 * prepared.expectation_z(1)
                    ).reshape(())

                dense_jvp = torch.func.jvp(dense_expectation, (parameters,), (tangent,))
                dense_primal = dense_jvp[0]
                dense_tangent = dense_jvp[1]
                dense = {
                    "primal": float(dense_primal.detach().cpu()),
                    "tangent": float(dense_tangent.detach().cpu()),
                }
            dist.barrier()

        row = {
            "rank": rank,
            "local_rank": local_rank,
            "node_rank": node_rank,
            "hostname": platform.node(),
            "device_name": torch.cuda.get_device_name(device),
            "elapsed_milliseconds": samples,
            "median_milliseconds": statistics.median(samples),
            "peak_memory_bytes": peak_memory,
            "primal": final_primal,
            "tangent": final_tangent,
            "route_measurement": route_measurement,
        }
        rows: list[dict[str, Any] | None] = [None] * world_size
        dist.all_gather_object(rows, row)
        complete_rows = [item for item in rows if item is not None]
        if rank != 0:
            return
        route_counts = [row["route_measurement"]["counts"] for row in complete_rows]
        if any(counts != route_counts[0] for counts in route_counts[1:]):
            raise RuntimeError(f"route mismatch across ranks: {route_counts}")
        global_samples = [
            max(float(row["elapsed_milliseconds"][index]) for row in complete_rows)
            for index in range(args.repeats)
        ]
        forward_executions = [
            {
                "rank": row["rank"],
                "node_rank": row["node_rank"],
                **summary,
            }
            for row in complete_rows
            for summary in row["route_measurement"]["forward_executions"]
        ]
        adjoint_sweeps = [
            {
                "rank": row["rank"],
                "node_rank": row["node_rank"],
                **sweep,
            }
            for row in complete_rows
            for sweep in row["route_measurement"]["adjoint_sweeps"]
        ]
        communication_bytes_by_rank = [
            sum(
                int(summary["communication_bytes"])
                for summary in row["route_measurement"]["forward_executions"]
            )
            + sum(
                sweep["communication_bytes"]
                for sweep in row["route_measurement"]["adjoint_sweeps"]
            )
            for row in complete_rows
        ]
        communication_count_by_rank = [
            sum(
                int(summary["communication_count"])
                for summary in row["route_measurement"]["forward_executions"]
            )
            + sum(
                sweep["communication_count"]
                for sweep in row["route_measurement"]["adjoint_sweeps"]
            )
            for row in complete_rows
        ]
        dense_verification = None
        if dense is not None:
            primal_error = max(
                abs(float(row["primal"]) - dense["primal"]) for row in complete_rows
            )
            tangent_error = max(
                abs(float(row["tangent"]) - dense["tangent"]) for row in complete_rows
            )
            tolerance = 2e-5 if real_dtype == torch.float32 else 2e-10
            if primal_error > tolerance or tangent_error > tolerance:
                raise RuntimeError(
                    "dense reference mismatch: "
                    f"primal_error={primal_error} tangent_error={tangent_error} "
                    f"tolerance={tolerance}"
                )
            dense_verification = {
                "max_abs_primal_error": primal_error,
                "max_abs_tangent_error": tangent_error,
                "tolerance": tolerance,
                "matched": True,
            }
        payload = {
            "schema": SCHEMA,
            "engine": args.engine,
            "source_commit": os.environ.get("SOURCE_COMMIT"),
            "flagquantum_source": str(Path(fq.__file__).resolve()),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "triton": importlib.metadata.version("triton"),
            "world_size": world_size,
            "local_world_size": local_world_size,
            "node_count": world_size // local_world_size,
            "distribution_semantics": "sharded_across_ranks",
            "rank_ownership": [
                {
                    "rank": row["rank"],
                    "node_rank": row["node_rank"],
                    "hostname": row["hostname"],
                    "forward_executions": [
                        summary["rank_ownership"]
                        for summary in row["route_measurement"]["forward_executions"]
                    ],
                }
                for row in complete_rows
            ],
            "memory": {
                "scope": "maximum CUDA allocator bytes allocated on each rank",
                "peak_allocated_bytes_by_rank": [
                    int(row["peak_memory_bytes"]) for row in complete_rows
                ],
            },
            "communication": {
                "scope": (
                    "Logical runtime-reported collectives in one unmeasured route "
                    "exercise before warmup; excludes benchmark synchronization, "
                    "timing all-reduces, and metric all-gathers."
                ),
                "communication_bytes": communication_bytes_by_rank,
                "communication_count": communication_count_by_rank,
                "forward_executions": forward_executions,
                "adjoint_sweeps": adjoint_sweeps,
            },
            "workload": {
                "circuit": args.circuit,
                "n_wires": args.n_wires,
                "layers": args.layers,
                "parameter_count": count,
                "active_parameter_count": active_parameters,
                "tangent_pattern": args.tangent_pattern,
                "dtype": str(real_dtype),
                "state_dtype": str(state_dtype),
                "observable_terms": [list(term) for term in fixed_terms],
            },
            "route_evidence": route_counts[0],
            "route_evidence_by_rank": [
                {"rank": row["rank"], **counts}
                for row, counts in zip(complete_rows, route_counts, strict=True)
            ],
            "warmups": args.warmups,
            "repeats": args.repeats,
            "timing_scope": "Synchronized end-to-end torch.func.jvp call; maximum rank elapsed host time after CUDA synchronization.",
            "global_samples_milliseconds": global_samples,
            "global_median_milliseconds": statistics.median(global_samples),
            "rank_rows": complete_rows,
            "dense_reference": dense,
            "dense_verification": dense_verification,
            "scalability_claim_allowed": False,
            "claim_scope": "same-workload forward-AD engine comparison only",
            "blockers": [
                "single node-pair measurement; no external baseline",
                (
                    "communication counters cover one unmeasured route exercise "
                    "and exclude benchmark synchronization"
                ),
            ],
            "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(json.dumps(payload, sort_keys=True))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
