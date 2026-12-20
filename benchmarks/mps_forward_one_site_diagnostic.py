#!/usr/bin/env python3
"""Diagnose one-site sweep batching on the public single-GPU MPS path.

This is a lightweight local diagnostic, not a release benchmark.  It records
the current public execution counts, the shape buckets a contiguous one-site
block can form, and whether the Triton one-site route is actually reached.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

_BENCHMARK_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BENCHMARK_DIR.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_BENCHMARK_DIR))

from mps_forward_cuquantum import (  # noqa: E402
    FAMILIES,
    GATE_CONSTRUCTIONS,
    _build_gate_specs,
    _build_prebuilt_circuit,
    _build_symbolic_circuit,
    _execute_flagquantum,
    _flagquantum_backend,
    _materialize_gate_matrices,
)

from flagquantum.simulation.gate_matrix import gate_matrix  # noqa: E402
from flagquantum.simulation.mps.local import run_local_mps  # noqa: E402
from flagquantum.simulation.mps.models import (  # noqa: E402
    CompiledMPSProgram,
    MPSConfig,
    _is_fusible_one_qubit_instruction,
)
from flagquantum.simulation.mps.site_kernels import (  # noqa: E402
    reset_site_kernel_stats,
    site_kernel_stats,
)
from flagquantum.simulation.mps.state import MPSState  # noqa: E402


def _percentile(values: Sequence[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(fraction * len(ordered)))
    return int(ordered[index])


@contextmanager
def _dispatch_counter() -> Iterator[Counter[str]]:
    """Count actual public-path dispatch without changing execution."""

    counts: Counter[str] = Counter()
    original_parametric = MPSState.apply_parametric_one
    original_one = MPSState.apply_one
    original_two = MPSState.apply_two
    original_two_bucket = MPSState.apply_two_bucket

    def counted_parametric(
        self: MPSState, name: str, theta: Any, qubit: int
    ) -> None:
        counts["parametric_ry" if name == "ry" else f"parametric_{name}"] += 1
        original_parametric(self, name, theta, qubit)

    def counted_one(self: MPSState, matrix: torch.Tensor, qubit: int) -> None:
        counts["matrix_one"] += 1
        original_one(self, matrix, qubit)

    def counted_two(
        self: MPSState,
        matrix: torch.Tensor,
        left_qubit: int,
        *,
        reverse: bool = False,
    ) -> None:
        counts["single_two"] += 1
        original_two(self, matrix, left_qubit, reverse=reverse)

    def counted_two_bucket(
        self: MPSState, matrices: Sequence[torch.Tensor], left_qubits: Sequence[int]
    ) -> None:
        counts["two_bucket_calls"] += 1
        counts["two_bucket_gates"] += len(left_qubits)
        original_two_bucket(self, matrices, left_qubits)

    MPSState.apply_parametric_one = counted_parametric  # type: ignore[method-assign]
    MPSState.apply_one = counted_one  # type: ignore[method-assign]
    MPSState.apply_two = counted_two  # type: ignore[method-assign]
    MPSState.apply_two_bucket = counted_two_bucket  # type: ignore[method-assign]
    try:
        yield counts
    finally:
        MPSState.apply_parametric_one = original_parametric  # type: ignore[method-assign]
        MPSState.apply_one = original_one  # type: ignore[method-assign]
        MPSState.apply_two = original_two  # type: ignore[method-assign]
        MPSState.apply_two_bucket = original_two_bucket  # type: ignore[method-assign]


def _static_program_summary(
    program: CompiledMPSProgram,
    instructions: Sequence[Any],
) -> dict[str, Any]:
    kinds = Counter(operation.kind for operation in program.operations)
    cx_bucket_gates = 0
    cx_bucket_operations = 0
    rxx_bucket_gates = 0
    rxx_bucket_operations = 0
    single_cx = 0
    single_rxx = 0
    for operation in program.operations:
        group = [instructions[index] for index in operation.instruction_indices]
        if operation.kind == "adjacent_two_bucket":
            names = [instruction.name for instruction in group]
            if any("cx" in name for name in names):
                cx_bucket_operations += 1
                cx_bucket_gates += sum("cx" in name for name in names)
            if any("rxx" in name for name in names):
                rxx_bucket_operations += 1
                rxx_bucket_gates += sum("rxx" in name for name in names)
        elif operation.kind == "adjacent_two":
            name = group[0].name
            if "cx" in name:
                single_cx += 1
            if "rxx" in name:
                single_rxx += 1
    return {
        "operation_kinds": dict(sorted(kinds.items())),
        "cx_bucket_operations": cx_bucket_operations,
        "cx_bucket_gates": cx_bucket_gates,
        "rxx_bucket_operations": rxx_bucket_operations,
        "rxx_bucket_gates": rxx_bucket_gates,
        "single_cx": single_cx,
        "single_rxx": single_rxx,
    }


def _flush_one_site_block(
    block: list[Any],
    mps: MPSState,
    result: dict[str, Any],
) -> None:
    if not block:
        return
    wire_order: list[int] = []
    for instruction in block:
        wire = int(instruction.wires[0])
        if wire not in wire_order:
            wire_order.append(wire)
    shapes = [tuple(int(value) for value in mps.tensors[wire].shape) for wire in wire_order]
    size_counts = Counter(shapes)
    sizes = list(size_counts.values())
    result["one_site_blocks"] += 1
    result["one_site_instructions"] += len(block)
    result["one_site_per_wire_applications"] += len(wire_order)
    result["one_site_prospective_shape_buckets"] += len(size_counts)
    result["one_site_prospective_bucket_gates"] += sum(
        count for count in sizes if count >= 2
    )
    result["one_site_prospective_bucket_sizes"].append(len(size_counts))
    result["one_site_prospective_max_bucket"] = max(
        int(result["one_site_prospective_max_bucket"]), max(sizes, default=0)
    )
    for instruction in block:
        mps.apply_instruction(instruction)
    block.clear()


def _prospective_schedule_summary(
    instructions: tuple[Any, ...],
    *,
    n_qubits: int,
    max_bond: int,
    device: torch.device,
) -> dict[str, Any]:
    """Simulate shape buckets without requiring the batching implementation."""

    program = CompiledMPSProgram.compile(
        instructions,
        signature=(
            n_qubits,
            1,
            str(device),
            torch.complex64,
            max_bond,
            0.0,
            True,
        ),
        fuse_single_qubit=True,
    )
    mps = MPSState.zero(
        n_qubits,
        bsz=1,
        device=device,
        dtype=torch.complex64,
        config=MPSConfig(max_bond=max_bond, cutoff=0.0),
    )
    result: dict[str, Any] = {
        "one_site_blocks": 0,
        "one_site_instructions": 0,
        "one_site_per_wire_applications": 0,
        "one_site_prospective_shape_buckets": 0,
        "one_site_prospective_bucket_gates": 0,
        "one_site_prospective_bucket_sizes": [],
        "one_site_prospective_max_bucket": 0,
    }
    block: list[Any] = []
    for operation in program.operations:
        group = [instructions[index] for index in operation.instruction_indices]
        if group and all(_is_fusible_one_qubit_instruction(item) for item in group):
            block.extend(group)
            continue
        _flush_one_site_block(block, mps, result)
        if operation.kind in {"adjacent_two", "adjacent_two_bucket"}:
            matrices = [
                gate_matrix(
                    instruction,
                    bsz=mps.bsz,
                    device=mps.device,
                    dtype=mps.dtype,
                )
                for instruction in group
            ]
            if operation.kind == "adjacent_two_bucket":
                mps.apply_two_bucket(
                    matrices,
                    [min(instruction.wires) for instruction in group],
                )
            else:
                mps.apply_instruction(group[0])
        else:
            for instruction in group:
                mps.apply_instruction(instruction)
    _flush_one_site_block(block, mps, result)
    sizes = result.pop("one_site_prospective_bucket_sizes")
    result["one_site_blocks_with_multiple_buckets"] = sum(size > 1 for size in sizes)
    result["one_site_prospective_median_buckets_per_block"] = (
        int(torch.tensor(sizes, dtype=torch.float64).median().item()) if sizes else 0
    )
    result["one_site_prospective_single_gate_buckets"] = max(
        0,
        result["one_site_per_wire_applications"]
        - result["one_site_prospective_bucket_gates"],
    )
    return result


def _run_case(
    *,
    family: str,
    n_qubits: int,
    depth: int,
    max_bond: int,
    construction: str,
    triton_mode: str,
    device: torch.device,
) -> dict[str, Any]:
    gates = _build_gate_specs(n_qubits, depth, family=family)
    matrices = _materialize_gate_matrices(gates, device=device)
    if construction == "public":
        circuit = _build_symbolic_circuit(n_qubits, gates, device=device)
    else:
        circuit = _build_prebuilt_circuit(
            n_qubits, gates, matrices, device=device
        )
    instructions = tuple(circuit.to_ir().instructions)
    program = CompiledMPSProgram.compile(
        instructions,
        signature=(
            n_qubits,
            1,
            str(device),
            torch.complex64,
            max_bond,
            0.0,
            True,
        ),
        fuse_single_qubit=True,
    )
    static = _static_program_summary(program, instructions)
    prospective = _prospective_schedule_summary(
        instructions,
        n_qubits=n_qubits,
        max_bond=max_bond,
        device=device,
    )

    backend = "fq-triton" if triton_mode == "1" else "fq-eager"
    with _flagquantum_backend(backend):
        _execute_flagquantum(
            circuit,
            n_qubits=n_qubits,
            max_bond=max_bond,
            cutoff=0.0,
            device=device,
            device_index=0,
        )
        reset_site_kernel_stats()
        with _dispatch_counter() as actual_dispatch:
            state = _execute_flagquantum(
                circuit,
                n_qubits=n_qubits,
                max_bond=max_bond,
                cutoff=0.0,
                device=device,
                device_index=0,
            )[0]
        kernel_stats = site_kernel_stats()

    summary = state.summary()
    return {
        "family": family,
        "n_qubits": n_qubits,
        "depth": depth,
        "max_bond": max_bond,
        "construction": construction,
        "triton_one_site_env": triton_mode,
        "gate_counts": dict(Counter(gate.name for gate in gates)),
        "static_program": static,
        "prospective_one_site_batching": prospective,
        "actual_dispatch": dict(sorted(actual_dispatch.items())),
        "actual_one_site_calls": int(
            actual_dispatch["parametric_ry"]
            + actual_dispatch["parametric_rz"]
            + actual_dispatch["matrix_one"]
        ),
        "state_counters": {
            "triton_one_site_regions": int(summary["triton_mps_one_site_regions"]),
            "triton_two_site_regions": int(summary["triton_mps_two_site_regions"]),
            "eager_two_site_regions": int(summary["eager_mps_two_site_regions"]),
            "spatial_two_site_bucket_count": int(
                summary["spatial_two_site_bucket_count"]
            ),
            "spatial_two_site_bucketed_gate_count": int(
                summary["spatial_two_site_bucketed_gate_count"]
            ),
            "spatial_one_site_bucket_count": int(
                summary.get("spatial_one_site_bucket_count", 0)
            ),
            "spatial_one_site_bucketed_gate_count": int(
                summary.get("spatial_one_site_bucketed_gate_count", 0)
            ),
        },
        "site_kernel_stats": {
            "ry_bucket_calls": int(kernel_stats["ry_bucket_calls"]),
            "triton_one_site_bucket_calls": int(
                kernel_stats["triton_one_site_bucket_calls"]
            ),
            "rxx_bucket_calls": int(kernel_stats["rxx_bucket_calls"]),
        },
        "state_norm": float(torch.linalg.vector_norm(state.to_statevector())),
    }


def _parse_list(value: str, allowed: Sequence[str], name: str) -> tuple[str, ...]:
    parsed = tuple(value.split(","))
    unknown = set(parsed) - set(allowed)
    if unknown:
        raise ValueError(f"unsupported {name}: {sorted(unknown)}")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", default="mixed,tfim")
    parser.add_argument("--qubits", default="12,16")
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--bond", type=int, default=64)
    parser.add_argument("--construction", default="public,prebuilt")
    parser.add_argument("--triton-mode", default="0,1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this diagnostic")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    families = _parse_list(args.family, FAMILIES, "family")
    constructions = _parse_list(
        args.construction, GATE_CONSTRUCTIONS, "construction"
    )
    triton_modes = _parse_list(args.triton_mode, ("0", "1"), "triton mode")
    qubits = tuple(int(item) for item in args.qubits.split(","))

    cases = []
    for family in families:
        for n_qubits in qubits:
            for construction in constructions:
                for triton_mode in triton_modes:
                    case = _run_case(
                        family=family,
                        n_qubits=n_qubits,
                        depth=args.depth,
                        max_bond=args.bond,
                        construction=construction,
                        triton_mode=triton_mode,
                        device=device,
                    )
                    cases.append(case)
                    print(
                        family,
                        f"{n_qubits}q",
                        construction,
                        f"triton={triton_mode}",
                        f"calls={case['actual_one_site_calls']}",
                        "buckets="
                        f"{case['prospective_one_site_batching']['one_site_prospective_shape_buckets']}",
                        flush=True,
                    )

    payload = {
        "schema": "flagquantum.benchmark.mps_forward_one_site_diagnostic.v1",
        "cuda_device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
