#!/usr/bin/env python3
"""Validate and benchmark MPS one-site gate absorption on CUDA."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from flagquantum.core.ir.circuit import Instruction  # noqa: E402
from flagquantum.errors import CapabilityError  # noqa: E402
import flagquantum.simulation.mps as fqmps  # noqa: E402
from flagquantum.simulation.mps.factorization import (  # noqa: E402
    mps_svd_fallback_stats,
    reset_mps_svd_fallback_stats,
)
from flagquantum.simulation.mps.models import (  # noqa: E402
    CompiledMPSProgram,
)
from flagquantum.simulation.mps.site_kernels import (  # noqa: E402
    reset_site_kernel_stats,
    site_kernel_stats,
)

from mps_forward_cuquantum import (  # noqa: E402
    GateSpec,
    _build_gate_specs,
    _build_prebuilt_circuit,
    _build_symbolic_circuit,
    _dense_reference,
    _flagquantum_backend,
    _materialize_gate_matrices,
    _percentile,
    _relative_l2,
    _write_json,
)

SCHEMA = "flagquantum.mps_one_site_absorb_check.v1"
ABSORB_ENV = "FQ_MPS_ONE_SITE_ABSORB"
TRITON_ENV_VARS = ("FQ_TRITON_MPS_TWO_SITE", "FQ_TRITON_MPS_ONE_SITE")

EXACT_STATE_TOL = 5e-5
EXACT_CANONICAL_TOL = 1e-4
GRAD_DENSE_TOL = 5e-4
GRAD_PAIR_TOL = 5e-4
TRUNCATED_STATE_PAIR_TOL = 8e-5
TRUNCATED_DISCARD_TOL = 5e-5
TRUNCATED_GRAD_PAIR_TOL = 2e-3


@dataclass(frozen=True)
class ExactCase:
    name: str
    n_qubits: int
    depth: int
    family: str
    construction: str
    backend: str
    bsz: int
    param_mode: str
    max_bond: int | None
    cutoff: float
    reference_kind: str


@dataclass(frozen=True)
class TruncationCase:
    name: str
    n_qubits: int
    depth: int
    family: str
    construction: str
    backend: str
    bsz: int
    param_mode: str
    max_bond: int | None
    cutoff: float
    reference_kind: str


@dataclass(frozen=True)
class GradientCase:
    name: str
    n_qubits: int
    depth: int
    family: str
    bsz: int
    max_bond: int | None
    cutoff: float
    truncated: bool


@dataclass(frozen=True)
class PerformanceCase:
    name: str
    n_qubits: int
    depth: int
    max_bond: int
    family: str
    construction: str
    backend: str
    bsz: int = 1


EXACT_CASES = (
    ExactCase(
        "dense_2q_mixed_public_eager",
        2,
        2,
        "mixed",
        "public",
        "fq-eager",
        1,
        "scalar",
        None,
        0.0,
        "benchmark_dense",
    ),
    ExactCase(
        "dense_3q_tfim_public_triton",
        3,
        2,
        "tfim",
        "public",
        "fq-triton",
        1,
        "scalar",
        None,
        0.0,
        "benchmark_dense",
    ),
    ExactCase(
        "dense_4q_mixed_prebuilt_eager",
        4,
        2,
        "mixed",
        "prebuilt",
        "fq-eager",
        1,
        "scalar",
        None,
        0.0,
        "benchmark_dense",
    ),
    ExactCase(
        "dense_4q_tfim_prebuilt_triton_batched",
        4,
        2,
        "tfim",
        "prebuilt",
        "fq-triton",
        3,
        "scalar",
        None,
        0.0,
        "benchmark_dense",
    ),
    ExactCase(
        "dense_3q_mixed_public_eager_bsz3_batched",
        3,
        2,
        "mixed",
        "public",
        "fq-eager",
        3,
        "batched",
        None,
        0.0,
        "statevector",
    ),
    ExactCase(
        "dense_4q_tfim_public_triton_bsz3_mixed_params",
        4,
        2,
        "tfim",
        "public",
        "fq-triton",
        3,
        "mixed",
        None,
        0.0,
        "statevector",
    ),
)

INTEGRATED_CASES = (
    ExactCase(
        "integrated_12q_mixed_prebuilt_eager_d16",
        12,
        16,
        "mixed",
        "prebuilt",
        "fq-eager",
        1,
        "scalar",
        64,
        0.0,
        "benchmark_dense",
    ),
    ExactCase(
        "integrated_12q_mixed_public_triton_d16",
        12,
        16,
        "mixed",
        "public",
        "fq-triton",
        1,
        "scalar",
        64,
        0.0,
        "benchmark_dense",
    ),
)

TRUNCATION_CASES = (
    TruncationCase(
        "trunc_max_bond_4q_mixed_public_eager",
        4,
        4,
        "mixed",
        "public",
        "fq-eager",
        1,
        "scalar",
        2,
        0.0,
        "benchmark_dense",
    ),
    TruncationCase(
        "trunc_max_bond_5q_tfim_public_eager_bsz2",
        5,
        4,
        "tfim",
        "public",
        "fq-eager",
        2,
        "batched",
        2,
        0.0,
        "statevector",
    ),
    TruncationCase(
        "trunc_cutoff_4q_mixed_public_eager",
        4,
        4,
        "mixed",
        "public",
        "fq-eager",
        1,
        "scalar",
        None,
        0.2,
        "benchmark_dense",
    ),
)

GRADIENT_CASES = (
    GradientCase(
        "exact_gradient_2q_mixed_bsz1",
        2,
        2,
        "mixed",
        1,
        None,
        0.0,
        False,
    ),
    GradientCase(
        "exact_gradient_3q_mixed_bsz2",
        3,
        2,
        "mixed",
        2,
        None,
        0.0,
        False,
    ),
    GradientCase(
        "trunc_gradient_max_bond_4q_mixed_bsz2",
        4,
        4,
        "mixed",
        2,
        2,
        0.0,
        True,
    ),
    GradientCase(
        "trunc_gradient_cutoff_4q_mixed_bsz1",
        4,
        4,
        "mixed",
        1,
        None,
        0.2,
        True,
    ),
)

CORE_PERF_CASES = (
    PerformanceCase(
        "mixed_12q_d32_b64_prebuilt_eager",
        12,
        32,
        64,
        "mixed",
        "prebuilt",
        "fq-eager",
    ),
    PerformanceCase(
        "mixed_16q_d32_b64_public_eager",
        16,
        32,
        64,
        "mixed",
        "public",
        "fq-eager",
    ),
    PerformanceCase(
        "mixed_16q_d32_b64_public_triton",
        16,
        32,
        64,
        "mixed",
        "public",
        "fq-triton",
    ),
)

EXTENDED_PERF_CASES = CORE_PERF_CASES + (
    PerformanceCase(
        "mixed_12q_d32_b64_public_eager",
        12,
        32,
        64,
        "mixed",
        "public",
        "fq-eager",
    ),
    PerformanceCase(
        "mixed_16q_d32_b64_prebuilt_eager",
        16,
        32,
        64,
        "mixed",
        "prebuilt",
        "fq-eager",
    ),
    PerformanceCase(
        "tfim_16q_d32_b64_public_eager",
        16,
        32,
        64,
        "tfim",
        "public",
        "fq-eager",
    ),
    PerformanceCase(
        "mixed_12q_d32_b64_public_eager_bsz3",
        12,
        32,
        64,
        "mixed",
        "public",
        "fq-eager",
        3,
    ),
)


def _parse_flag(value: str | None, *, default: str = "1") -> bool:
    raw = default if value is None else value
    return raw.strip().lower() not in {"0", "false", "off", "no"}


def _absorb_setting(enabled: bool) -> Any:
    class _Setting:
        def __enter__(self) -> None:
            self.previous = os.environ.get(ABSORB_ENV)
            os.environ[ABSORB_ENV] = "1" if enabled else "0"

        def __exit__(self, *args: object) -> None:
            if self.previous is None:
                os.environ.pop(ABSORB_ENV, None)
            else:
                os.environ[ABSORB_ENV] = self.previous

    return _Setting()


def _environment(device_index: int) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain=v1"],
            cwd=_REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None
        status = ""
    try:
        import triton

        triton_version = getattr(triton, "__version__", None)
    except ImportError:
        triton_version = None
    try:
        import cuquantum

        cuquantum_version = getattr(cuquantum, "__version__", None)
    except ImportError:
        cuquantum_version = None
    return {
        "cuda_device": (
            torch.cuda.get_device_name(device_index)
            if torch.cuda.is_available()
            else None
        ),
        "cuda_runtime": torch.version.cuda,
        "cuquantum": cuquantum_version,
        "process_absorb": _parse_flag(os.environ.get(ABSORB_ENV)),
        "raw_absorb_env": os.environ.get(ABSORB_ENV),
        "source_commit": commit,
        "source_tree_dirty": bool(status.strip()),
        "torch": torch.__version__,
        "triton": triton_version,
    }


def _instruction(
    name: str,
    wires: Sequence[int],
    *,
    params: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Instruction:
    return Instruction(
        name,
        tuple(int(wire) for wire in wires),
        dict(params or {}),
        None,
        dict(metadata or {}),
    )


def _compile(
    instructions: Sequence[Instruction],
    *,
    absorb: bool,
    fuse: bool,
) -> CompiledMPSProgram:
    return CompiledMPSProgram.compile(
        tuple(instructions),
        signature=("mps-one-site-absorb-check", absorb, fuse),
        fuse_single_qubit=fuse,
        absorb_one_site=absorb,
    )


def _program_descriptor(program: CompiledMPSProgram) -> dict[str, Any]:
    kinds = Counter(operation.kind for operation in program.operations)
    absorbed_groups = [
        group
        for operation in program.operations
        for group in operation.absorbed_one_site_indices
    ]
    return {
        "absorbed_one_site_count": sum(len(group) for group in absorbed_groups),
        "absorbed_one_site_indices": [
            list(group) for group in absorbed_groups
        ],
        "operations": [
            {
                "absorbed_one_site_indices": [
                    list(group) for group in operation.absorbed_one_site_indices
                ],
                "instruction_indices": list(operation.instruction_indices),
                "kind": operation.kind,
                "qubits": list(operation.qubits),
            }
            for operation in program.operations
        ],
        "operation_kinds": dict(sorted(kinds.items())),
    }


def _compile_checks() -> tuple[list[dict[str, Any]], int]:
    ry = lambda wire, theta=0.1: _instruction(  # noqa: E731
        "ry", (wire,), params={"theta": theta}
    )
    rz = lambda wire, theta=0.2: _instruction(  # noqa: E731
        "rz", (wire,), params={"theta": theta}
    )
    cx = lambda left, right: _instruction("cx", (left, right))  # noqa: E731
    records: list[dict[str, Any]] = []
    failures = 0

    def record(name: str, passed: bool, **details: Any) -> None:
        nonlocal failures
        failures += int(not passed)
        records.append({"name": name, "passed": bool(passed), **details})

    disabled = _compile((ry(0), ry(1), cx(0, 1)), absorb=False, fuse=False)
    record(
        "disabled_keeps_one_site_operation",
        _program_descriptor(disabled)["operation_kinds"]
        == {"adjacent_two": 1, "one": 2}
        and _program_descriptor(disabled)["absorbed_one_site_count"] == 0,
        program=_program_descriptor(disabled),
    )

    disjoint = _compile(
        (ry(0), ry(1), ry(2), ry(3), cx(0, 1), cx(2, 3)),
        absorb=True,
        fuse=False,
    )
    disjoint_record = _program_descriptor(disjoint)
    record(
        "disjoint_pairs_absorb_into_bucket",
        disjoint_record["operation_kinds"] == {"adjacent_two_bucket": 1}
        and disjoint_record["absorbed_one_site_indices"]
        == [[0, 1], [2, 3]],
        program=disjoint_record,
    )

    partial = _compile(
        (
            ry(0),
            _instruction(
                "x",
                (1,),
                metadata={"is_dynamic": True},
            ),
            ry(2),
            ry(3),
            cx(0, 1),
            cx(2, 3),
        ),
        absorb=True,
        fuse=False,
    )
    partial_record = _program_descriptor(partial)
    record(
        "blocked_pair_does_not_block_other_pair",
        partial_record["operation_kinds"]
        == {"adjacent_two_bucket": 1, "one": 2}
        and partial_record["absorbed_one_site_indices"] == [[], [2, 3]],
        program=partial_record,
    )

    unrelated = _compile(
        (
            ry(0),
            ry(1),
            _instruction(
                "x",
                (2,),
                metadata={"is_dynamic": True},
            ),
            cx(0, 1),
        ),
        absorb=True,
        fuse=False,
    )
    unrelated_record = _program_descriptor(unrelated)
    record(
        "unrelated_nonabsorbable_operation_does_not_block_pair",
        unrelated_record["operation_kinds"]
        == {"adjacent_two": 1, "one": 1}
        and unrelated_record["absorbed_one_site_indices"] == [[0, 1]],
        program=unrelated_record,
    )

    for fuse in (False, True):
        ordered = _compile(
            (ry(0), rz(0), ry(0, 0.3), cx(0, 1)),
            absorb=True,
            fuse=fuse,
        )
        ordered_record = _program_descriptor(ordered)
        record(
            f"multiple_gates_on_same_wire_preserve_order_fuse_{int(fuse)}",
            ordered_record["operation_kinds"] == {"adjacent_two": 1}
            and ordered_record["absorbed_one_site_indices"] == [[0, 1, 2]],
            program=ordered_record,
        )

    protected = (
        (
            "measure",
            _instruction(
                "measure",
                (1,),
                metadata={"is_dynamic": True, "classical_bit": 0},
            ),
        ),
        (
            "reset",
            _instruction(
                "reset",
                (1,),
                metadata={"is_dynamic": True},
            ),
        ),
        (
            "channel",
            _instruction(
                "bit_flip",
                (1,),
                params={"probability": 0.1},
                metadata={"is_channel": True},
            ),
        ),
        (
            "dynamic",
            _instruction(
                "x",
                (1,),
                metadata={"is_dynamic": True},
            ),
        ),
        (
            "conditions",
            _instruction(
                "x",
                (1,),
                metadata={"conditions": ((0, 1),)},
            ),
        ),
        (
            "condition_clauses",
            _instruction(
                "x",
                (1,),
                metadata={"condition_clauses": (((0, 1),),)},
            ),
        ),
    )
    for label, instruction in protected:
        program = _compile(
            (ry(0), instruction, cx(0, 1)),
            absorb=True,
            fuse=False,
        )
        descriptor = _program_descriptor(program)
        record(
            f"{label}_is_not_absorbed",
            descriptor["operation_kinds"]
            == {"adjacent_two": 1, "one": 2}
            and descriptor["absorbed_one_site_count"] == 0
            and descriptor["absorbed_one_site_indices"] == [],
            program=descriptor,
        )

    remote = _compile(
        (ry(0), ry(2), cx(0, 2)),
        absorb=True,
        fuse=False,
    )
    remote_descriptor = _program_descriptor(remote)
    record(
        "remote_two_site_does_not_absorb",
        remote_descriptor["operation_kinds"]
        == {"one": 2, "remote_two": 1}
        and remote_descriptor["absorbed_one_site_count"] == 0,
        program=remote_descriptor,
    )

    reversed_adjacent = _compile(
        (ry(0), ry(1), cx(1, 0)),
        absorb=True,
        fuse=False,
    )
    reversed_descriptor = _program_descriptor(reversed_adjacent)
    record(
        "reverse_ordered_adjacent_two_site_stays_unabsorbed",
        reversed_descriptor["operation_kinds"]
        == {"adjacent_two": 1, "one": 2}
        and reversed_descriptor["absorbed_one_site_count"] == 0,
        program=reversed_descriptor,
    )

    trailing = _compile(
        (ry(0), cx(0, 1), ry(0)),
        absorb=True,
        fuse=False,
    )
    trailing_descriptor = _program_descriptor(trailing)
    record(
        "trailing_one_site_remains_after_two_site",
        trailing_descriptor["operation_kinds"]
        == {"adjacent_two": 1, "one": 1}
        and trailing_descriptor["absorbed_one_site_indices"] == [[0]],
        program=trailing_descriptor,
    )
    return records, failures


def _parameter_values(
    base: float,
    *,
    bsz: int,
    parameter_index: int,
    device: torch.device,
) -> torch.Tensor:
    if bsz == 1:
        return torch.tensor(base, dtype=torch.float32, device=device)
    offsets = torch.arange(bsz, dtype=torch.float32, device=device)
    sign = 1.0 if parameter_index % 2 == 0 else -1.0
    return (
        base
        + sign
        * 0.037
        * (offsets - float(bsz - 1) * 0.5)
    )


def _build_public_circuit(
    n_qubits: int,
    gates: Sequence[GateSpec],
    *,
    bsz: int,
    param_mode: str,
    device: torch.device,
) -> Any:
    if param_mode == "scalar" and bsz == 1:
        return _build_symbolic_circuit(n_qubits, gates, device=device)

    import flagquantum as fq

    circuit = fq.Circuit(
        n_qubits,
        bsz=bsz,
        device=device,
        dtype=torch.complex64,
    )
    parameter_index = 0
    for gate in gates:
        if gate.name == "cx":
            circuit.cx(*gate.wires)
            continue
        if gate.theta is None:
            getattr(circuit, gate.name)(*gate.wires)
            continue
        batched = param_mode == "batched" or (
            param_mode == "mixed" and parameter_index % 2 == 1
        )
        theta = _parameter_values(
            float(gate.theta),
            bsz=bsz if batched else 1,
            parameter_index=parameter_index,
            device=device,
        )
        getattr(circuit, gate.name)(*gate.wires, theta=theta)
        parameter_index += 1
    return circuit


def _build_case_circuit(
    n_qubits: int,
    gates: Sequence[GateSpec],
    matrices: Sequence[torch.Tensor] | None,
    *,
    construction: str,
    bsz: int,
    param_mode: str,
    device: torch.device,
) -> Any:
    if construction == "public":
        return _build_public_circuit(
            n_qubits,
            gates,
            bsz=bsz,
            param_mode=param_mode,
            device=device,
        )
    if construction == "prebuilt":
        if matrices is None:
            raise ValueError("prebuilt circuit requires materialized matrices")
        return _build_prebuilt_circuit(
            n_qubits,
            gates,
            matrices,
            bsz=bsz,
            device=device,
        )
    raise ValueError(f"unsupported construction {construction!r}")


def _dense_circuit_reference(circuit: Any, *, bsz: int) -> torch.Tensor:
    with torch.no_grad():
        state = circuit.state()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return state.detach().cpu().to(torch.complex128).reshape(bsz, -1)


def _dense_reference_for_case(
    gates: Sequence[GateSpec],
    *,
    n_qubits: int,
    bsz: int,
    reference_kind: str,
    construction: str,
    param_mode: str,
    device: torch.device,
) -> torch.Tensor:
    if reference_kind == "benchmark_dense":
        reference = _dense_reference(n_qubits, gates).to(torch.complex128)
        return reference.unsqueeze(0).expand(bsz, -1).clone()
    if reference_kind == "statevector":
        circuit = _build_public_circuit(
            n_qubits,
            gates,
            bsz=bsz,
            param_mode=param_mode,
            device=device,
        )
        return _dense_circuit_reference(circuit, bsz=bsz)
    raise ValueError(f"unsupported reference kind {reference_kind!r}")


def _run_mps_state(
    circuit: Any,
    *,
    device: torch.device,
    absorb: bool,
    backend: str,
    max_bond: int | None,
    cutoff: float,
    truncated_gradient: str = "refuse",
) -> Any:
    with _absorb_setting(absorb), _flagquantum_backend(backend), torch.no_grad():
        state = fqmps.run_mps(
            circuit,
            device=device,
            dtype=torch.complex64,
            max_bond=max_bond,
            cutoff=cutoff,
            truncated_gradient=truncated_gradient,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    return state


def _state_diagnostics(state: Any) -> dict[str, Any]:
    summary = state.summary()
    records = [record.summary() for record in state.truncation_records]
    discarded = [float(record["discarded_weight"]) for record in records]
    return {
        "bond_dims": list(state.bond_dims),
        "canonical_residuals": {
            "left": float(summary["left_canonical_residual"]),
            "mixed": float(summary["mixed_canonical_residual"]),
            "right": float(summary["right_canonical_residual"]),
        },
        "discarded_weights": discarded,
        "gradient_exactness": summary["gradient_exactness"],
        "regions": {
            "eager_two_site_regions": int(state.eager_two_site_regions),
            "fixed_rank_qr_regions": int(state.fixed_rank_qr_regions),
            "local_swap_count": int(state.local_swap_count),
            "spatial_two_site_bucket_count": int(
                state.spatial_two_site_bucket_count
            ),
            "spatial_two_site_bucketed_gate_count": int(
                state.spatial_two_site_bucketed_gate_count
            ),
            "triton_one_site_regions": int(state.triton_one_site_regions),
            "triton_two_site_regions": int(state.triton_two_site_regions),
        },
        "state_norm": {
            "max": float(summary["state_norm_max"]),
            "min": float(summary["state_norm_min"]),
        },
        "total_discarded_weight": float(sum(discarded)),
        "truncation_record_count": len(records),
        "truncation_records": records,
    }


def _statevector_metrics(
    actual: torch.Tensor,
    expected: torch.Tensor,
) -> dict[str, Any]:
    actual_cpu = actual.detach().cpu().to(torch.complex128).reshape(
        expected.shape
    )
    expected_cpu = expected.detach().cpu().to(torch.complex128)
    actual_norm = torch.linalg.vector_norm(actual_cpu, dim=-1)
    expected_norm = torch.linalg.vector_norm(expected_cpu, dim=-1)
    return {
        "max_abs_norm_delta": float(
            torch.max(torch.abs(actual_norm - expected_norm)).item()
        ),
        "relative_l2": _relative_l2(actual_cpu, expected_cpu),
    }


def _canonical_check(
    diagnostics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    off = diagnostics["off"]["canonical_residuals"]
    on = diagnostics["on"]["canonical_residuals"]
    deltas = {
        name: abs(float(on[name]) - float(off[name]))
        for name in ("left", "mixed", "right")
    }
    max_left = max(float(off["left"]), float(on["left"]))
    max_delta = max(deltas.values())
    return {
        "delta_max": max_delta,
        "deltas": deltas,
        "left_max": max_left,
        "passed": (
            max_left <= EXACT_CANONICAL_TOL
            and max_delta <= EXACT_CANONICAL_TOL
        ),
    }


def _program_stats_from_circuit(circuit: Any) -> dict[str, Any]:
    programs = [
        value
        for key, value in getattr(circuit, "_backend_programs", {}).items()
        if key and key[0] == "mps"
    ]
    if not programs:
        return {
            "absorbed_one_site_count": 0,
            "adjacent_operations_with_absorption": 0,
            "operation_kinds": {},
        }
    program = programs[-1]
    absorbed_groups = [
        group
        for operation in program.operations
        for group in operation.absorbed_one_site_indices
    ]
    return {
        "absorbed_one_site_count": sum(len(group) for group in absorbed_groups),
        "adjacent_operations_with_absorption": sum(
            bool(operation.absorbed_one_site_indices)
            for operation in program.operations
        ),
        "operation_kinds": dict(
            sorted(
                Counter(operation.kind for operation in program.operations).items()
            )
        ),
    }


def _compare_records(
    off_records: Sequence[dict[str, Any]],
    on_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    exact_fields = ("bond", "kept_rank", "original_rank", "source")
    field_mismatches: list[dict[str, Any]] = []
    max_discarded_delta = 0.0
    for index, (left, right) in enumerate(zip(off_records, on_records)):
        for field in exact_fields:
            if left[field] != right[field]:
                field_mismatches.append(
                    {
                        "field": field,
                        "index": index,
                        "off": left[field],
                        "on": right[field],
                    }
                )
        max_discarded_delta = max(
            max_discarded_delta,
            abs(
                float(left["discarded_weight"])
                - float(right["discarded_weight"])
            ),
        )
    return {
        "count_match": len(off_records) == len(on_records),
        "field_mismatches": field_mismatches,
        "max_discarded_weight_delta": max_discarded_delta,
    }


def _evaluate_exact_case(
    case: ExactCase,
    *,
    device: torch.device,
    require_triton_route: bool,
) -> dict[str, Any]:
    gates = _build_gate_specs(case.n_qubits, case.depth, family=case.family)
    matrices = (
        _materialize_gate_matrices(gates, device=device)
        if case.construction == "prebuilt"
        else None
    )
    reference = _dense_reference_for_case(
        gates,
        n_qubits=case.n_qubits,
        bsz=case.bsz,
        reference_kind=case.reference_kind,
        construction=case.construction,
        param_mode=case.param_mode,
        device=device,
    )
    trials: dict[str, dict[str, Any]] = {}
    statevectors: dict[str, torch.Tensor] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    for label, absorb in (("off", False), ("on", True)):
        circuit = _build_case_circuit(
            case.n_qubits,
            gates,
            matrices,
            construction=case.construction,
            bsz=case.bsz,
            param_mode=case.param_mode,
            device=device,
        )
        state = _run_mps_state(
            circuit,
            device=device,
            absorb=absorb,
            backend=case.backend,
            max_bond=case.max_bond,
            cutoff=case.cutoff,
        )
        statevector = state.to_statevector()
        statevectors[label] = statevector.detach().cpu().to(torch.complex128)
        diagnostics[label] = _state_diagnostics(state)
        trials[label] = {
            "diagnostics": diagnostics[label],
            "program": _program_stats_from_circuit(circuit),
            "statevector_vs_reference": _statevector_metrics(
                statevector, reference
            ),
        }

    pair_metrics = _statevector_metrics(
        statevectors["on"], statevectors["off"]
    )
    record_comparison = _compare_records(
        diagnostics["off"]["truncation_records"],
        diagnostics["on"]["truncation_records"],
    )
    canonical_check = _canonical_check(diagnostics)
    canonical_max = max(
        max(trial["diagnostics"]["canonical_residuals"].values())
        for trial in trials.values()
    )
    reference_error_max = max(
        trial["statevector_vs_reference"]["relative_l2"]
        for trial in trials.values()
    )
    reference_norm_error_max = max(
        trial["statevector_vs_reference"]["max_abs_norm_delta"]
        for trial in trials.values()
    )
    triton_regions_min = min(
        trial["diagnostics"]["regions"]["triton_one_site_regions"]
        + trial["diagnostics"]["regions"]["triton_two_site_regions"]
        for trial in trials.values()
    )
    passed = (
        reference_error_max <= EXACT_STATE_TOL
        and reference_norm_error_max <= EXACT_STATE_TOL
        and pair_metrics["relative_l2"] <= EXACT_STATE_TOL
        and pair_metrics["max_abs_norm_delta"] <= EXACT_STATE_TOL
        and canonical_check["passed"]
        and diagnostics["off"]["bond_dims"] == diagnostics["on"]["bond_dims"]
        and record_comparison["count_match"]
        and diagnostics["off"]["truncation_record_count"] == 0
        and diagnostics["on"]["truncation_record_count"] == 0
        and trials["off"]["program"]["absorbed_one_site_count"] == 0
        and trials["on"]["program"]["absorbed_one_site_count"] > 0
        and (
            not require_triton_route or triton_regions_min > 0
        )
    )
    return {
        "backend": case.backend,
        "bsz": case.bsz,
        "canonical_check": canonical_check,
        "construction": case.construction,
        "cutoff": case.cutoff,
        "depth": case.depth,
        "family": case.family,
        "max_bond": case.max_bond,
        "max_canonical_residual": canonical_max,
        "name": case.name,
        "n_qubits": case.n_qubits,
        "pair_statevector": pair_metrics,
        "param_mode": case.param_mode,
        "passed": bool(passed),
        "record_comparison": record_comparison,
        "reference_kind": case.reference_kind,
        "require_triton_route": require_triton_route,
        "trials": trials,
        "triton_regions_min": triton_regions_min,
    }


def _evaluate_truncation_case(
    case: TruncationCase,
    *,
    device: torch.device,
) -> dict[str, Any]:
    gates = _build_gate_specs(case.n_qubits, case.depth, family=case.family)
    matrices = (
        _materialize_gate_matrices(gates, device=device)
        if case.construction == "prebuilt"
        else None
    )
    reference = _dense_reference_for_case(
        gates,
        n_qubits=case.n_qubits,
        bsz=case.bsz,
        reference_kind=case.reference_kind,
        construction=case.construction,
        param_mode=case.param_mode,
        device=device,
    )
    trials: dict[str, dict[str, Any]] = {}
    statevectors: dict[str, torch.Tensor] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    for label, absorb in (("off", False), ("on", True)):
        circuit = _build_case_circuit(
            case.n_qubits,
            gates,
            matrices,
            construction=case.construction,
            bsz=case.bsz,
            param_mode=case.param_mode,
            device=device,
        )
        state = _run_mps_state(
            circuit,
            device=device,
            absorb=absorb,
            backend=case.backend,
            max_bond=case.max_bond,
            cutoff=case.cutoff,
        )
        statevector = state.to_statevector()
        statevectors[label] = statevector.detach().cpu().to(torch.complex128)
        diagnostics[label] = _state_diagnostics(state)
        trials[label] = {
            "diagnostics": diagnostics[label],
            "program": _program_stats_from_circuit(circuit),
            "statevector_vs_dense": _statevector_metrics(
                statevector, reference
            ),
        }

    pair_metrics = _statevector_metrics(
        statevectors["on"], statevectors["off"]
    )
    record_comparison = _compare_records(
        diagnostics["off"]["truncation_records"],
        diagnostics["on"]["truncation_records"],
    )
    canonical_check = _canonical_check(diagnostics)
    canonical_max = max(
        max(trial["diagnostics"]["canonical_residuals"].values())
        for trial in trials.values()
    )
    passed = (
        pair_metrics["relative_l2"] <= TRUNCATED_STATE_PAIR_TOL
        and pair_metrics["max_abs_norm_delta"] <= TRUNCATED_STATE_PAIR_TOL
        and canonical_check["passed"]
        and diagnostics["off"]["bond_dims"] == diagnostics["on"]["bond_dims"]
        and diagnostics["off"]["total_discarded_weight"] > 0.0
        and diagnostics["on"]["total_discarded_weight"] > 0.0
        and record_comparison["count_match"]
        and not record_comparison["field_mismatches"]
        and record_comparison["max_discarded_weight_delta"]
        <= TRUNCATED_DISCARD_TOL
        and trials["off"]["program"]["absorbed_one_site_count"] == 0
        and trials["on"]["program"]["absorbed_one_site_count"] > 0
    )
    return {
        "backend": case.backend,
        "bsz": case.bsz,
        "canonical_check": canonical_check,
        "construction": case.construction,
        "cutoff": case.cutoff,
        "depth": case.depth,
        "family": case.family,
        "max_bond": case.max_bond,
        "max_canonical_residual": canonical_max,
        "name": case.name,
        "n_qubits": case.n_qubits,
        "pair_statevector": pair_metrics,
        "param_mode": case.param_mode,
        "passed": bool(passed),
        "record_comparison": record_comparison,
        "reference_kind": case.reference_kind,
        "trials": trials,
    }


def _gradient_ansatz_layout(
    n_qubits: int,
    depth: int,
    family: str,
) -> tuple[list[tuple[str, tuple[int, ...], int | None]], int]:
    entries: list[tuple[str, tuple[int, ...], int | None]] = []
    parameter_index = 0
    for layer in range(depth):
        for qubit in range(n_qubits):
            entries.append(("ry", (qubit,), parameter_index))
            parameter_index += 1
        if family == "mixed":
            parity = layer % 2
            for qubit in range(parity, n_qubits - 1, 2):
                entries.append(("cx", (qubit, qubit + 1), None))
            for qubit in range(n_qubits):
                entries.append(("rz", (qubit,), parameter_index))
                parameter_index += 1
            parity = 1 - parity
            for qubit in range(parity, n_qubits - 1, 2):
                entries.append(("rxx", (qubit, qubit + 1), parameter_index))
                parameter_index += 1
        elif family == "tfim":
            parity = layer % 2
            for qubit in range(parity, n_qubits - 1, 2):
                entries.append(("rxx", (qubit, qubit + 1), parameter_index))
                parameter_index += 1
            for qubit in range(n_qubits):
                entries.append(("rz", (qubit,), parameter_index))
                parameter_index += 1
            parity = 1 - parity
            for qubit in range(parity, n_qubits - 1, 2):
                entries.append(("rxx", (qubit, qubit + 1), parameter_index))
                parameter_index += 1
        else:
            raise ValueError(f"unsupported family {family!r}")
    return entries, parameter_index


def _gradient_circuit(
    n_qubits: int,
    depth: int,
    family: str,
    angles: torch.Tensor,
    *,
    device: torch.device,
) -> Any:
    import flagquantum as fq

    entries, _ = _gradient_ansatz_layout(n_qubits, depth, family)
    circuit = fq.Circuit(
        n_qubits,
        bsz=int(angles.shape[1]),
        device=device,
        dtype=torch.complex64,
    )
    for name, wires, parameter_index in entries:
        if parameter_index is None:
            getattr(circuit, name)(*wires)
        else:
            getattr(circuit, name)(
                *wires,
                theta=angles[parameter_index],
            )
    return circuit


def _base_angles(
    n_qubits: int,
    depth: int,
    family: str,
    bsz: int,
    *,
    parameter_count: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    values = 0.18 * torch.randn(
        (parameter_count, bsz),
        generator=generator,
        dtype=torch.float32,
    )
    if bsz > 1:
        offsets = torch.arange(bsz, dtype=torch.float32) - float(bsz - 1) * 0.5
        values = values + 0.05 * offsets.unsqueeze(0)
    return values.to(device=device, dtype=torch.float32)


def _objective_weights(
    n_qubits: int,
    bsz: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = 2**n_qubits
    indices = torch.arange(
        bsz * width,
        dtype=torch.float32,
        device=device,
    ).reshape(bsz, width)
    real = torch.sin(indices * 0.173) + 0.2
    imag = torch.cos(indices * 0.291) - 0.1
    return real, imag


def _objective(
    statevector: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    real_weight, imag_weight = weights
    return (
        statevector.real * real_weight
        + statevector.imag * imag_weight
    ).sum()


def _gradient_trial(
    case: GradientCase,
    *,
    absorb: bool,
    backend: str,
    truncated_gradient: str,
    base_angles: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    leaf = base_angles.detach().clone().requires_grad_(True)
    circuit = _gradient_circuit(
        case.n_qubits,
        case.depth,
        case.family,
        leaf,
        device=device,
    )
    exactness = None
    refusal = None
    gradient = None
    with _absorb_setting(absorb), _flagquantum_backend(backend):
        if truncated_gradient == "dense":
            statevector = circuit.state()
        else:
            state = fqmps.run_mps(
                circuit,
                device=device,
                dtype=torch.complex64,
                max_bond=case.max_bond,
                cutoff=case.cutoff,
                truncated_gradient=truncated_gradient,
            )
            statevector = state.to_statevector()
            exactness = state.summary()["gradient_exactness"]
        loss = _objective(statevector, weights)
        try:
            loss.backward()
        except CapabilityError as exc:
            refusal = str(exc)
    if leaf.grad is not None:
        gradient = leaf.grad.detach().cpu().to(torch.float32)
        if not bool(torch.isfinite(gradient).all()):
            gradient = None
    return {
        "absorb": absorb,
        "exactness": exactness,
        "finite_gradient": gradient is not None,
        "gradient": gradient,
        "gradient_shape": (
            list(gradient.shape) if gradient is not None else None
        ),
        "refusal": refusal,
        "refused": refusal is not None,
    }


def _gradient_metrics(
    actual: torch.Tensor | None,
    expected: torch.Tensor | None,
) -> dict[str, Any]:
    if actual is None or expected is None:
        return {
            "max_abs_delta": None,
            "relative_l2": None,
        }
    denominator = torch.linalg.vector_norm(expected)
    if float(denominator) == 0.0:
        relative = float(torch.linalg.vector_norm(actual))
    else:
        relative = float(
            torch.linalg.vector_norm(actual - expected) / denominator
        )
    return {
        "max_abs_delta": float(torch.max(torch.abs(actual - expected)).item()),
        "relative_l2": relative,
    }


def _serialize_gradient_trial(trial: dict[str, Any]) -> dict[str, Any]:
    gradient = trial["gradient"]
    return {
        **trial,
        "gradient": gradient.tolist() if gradient is not None else None,
    }


def _evaluate_gradient_case(
    case: GradientCase,
    *,
    device: torch.device,
) -> dict[str, Any]:
    layout, parameter_count = _gradient_ansatz_layout(
        case.n_qubits,
        case.depth,
        case.family,
    )
    del layout
    base_angles = _base_angles(
        case.n_qubits,
        case.depth,
        case.family,
        case.bsz,
        parameter_count=parameter_count,
        seed=4001 + case.n_qubits * 17 + case.depth * 31 + case.bsz,
        device=device,
    )
    weights = _objective_weights(
        case.n_qubits,
        case.bsz,
        device=device,
    )
    if not case.truncated:
        dense = _gradient_trial(
            case,
            absorb=False,
            backend="fq-eager",
            truncated_gradient="dense",
            base_angles=base_angles,
            weights=weights,
            device=device,
        )
        off = _gradient_trial(
            case,
            absorb=False,
            backend="fq-eager",
            truncated_gradient="refuse",
            base_angles=base_angles,
            weights=weights,
            device=device,
        )
        on = _gradient_trial(
            case,
            absorb=True,
            backend="fq-eager",
            truncated_gradient="refuse",
            base_angles=base_angles,
            weights=weights,
            device=device,
        )
        pair = _gradient_metrics(on["gradient"], off["gradient"])
        on_vs_dense = _gradient_metrics(on["gradient"], dense["gradient"])
        off_vs_dense = _gradient_metrics(off["gradient"], dense["gradient"])
        passed = (
            not off["refused"]
            and not on["refused"]
            and off["exactness"] == "exact"
            and on["exactness"] == "exact"
            and off["finite_gradient"]
            and on["finite_gradient"]
            and dense["finite_gradient"]
            and pair["relative_l2"] is not None
            and pair["relative_l2"] <= GRAD_PAIR_TOL
            and on_vs_dense["relative_l2"] is not None
            and on_vs_dense["relative_l2"] <= GRAD_DENSE_TOL
            and off_vs_dense["relative_l2"] is not None
            and off_vs_dense["relative_l2"] <= GRAD_DENSE_TOL
        )
        trials = {
            "dense": _serialize_gradient_trial(dense),
            "off": _serialize_gradient_trial(off),
            "on": _serialize_gradient_trial(on),
        }
        return {
            "bsz": case.bsz,
            "cutoff": case.cutoff,
            "depth": case.depth,
            "family": case.family,
            "max_bond": case.max_bond,
            "name": case.name,
            "n_qubits": case.n_qubits,
            "off_vs_dense": off_vs_dense,
            "on_vs_dense": on_vs_dense,
            "pair": pair,
            "passed": bool(passed),
            "trials": trials,
            "truncated": False,
        }

    refuse = {
        "off": _gradient_trial(
            case,
            absorb=False,
            backend="fq-eager",
            truncated_gradient="refuse",
            base_angles=base_angles,
            weights=weights,
            device=device,
        ),
        "on": _gradient_trial(
            case,
            absorb=True,
            backend="fq-eager",
            truncated_gradient="refuse",
            base_angles=base_angles,
            weights=weights,
            device=device,
        ),
    }
    projected = {
        "off": _gradient_trial(
            case,
            absorb=False,
            backend="fq-eager",
            truncated_gradient="projected_stop_subspace",
            base_angles=base_angles,
            weights=weights,
            device=device,
        ),
        "on": _gradient_trial(
            case,
            absorb=True,
            backend="fq-eager",
            truncated_gradient="projected_stop_subspace",
            base_angles=base_angles,
            weights=weights,
            device=device,
        ),
    }
    projected_pair = _gradient_metrics(
        projected["on"]["gradient"],
        projected["off"]["gradient"],
    )
    refusal_messages_ok = all(
        trial["refused"]
        and trial["refusal"] is not None
        and "projected_stop_subspace" in trial["refusal"]
        for trial in refuse.values()
    )
    passed = (
        refusal_messages_ok
        and refuse["off"]["exactness"] == "refused"
        and refuse["on"]["exactness"] == "refused"
        and not projected["off"]["refused"]
        and not projected["on"]["refused"]
        and projected["off"]["exactness"]
        == "approximate_projected_subspace"
        and projected["on"]["exactness"]
        == "approximate_projected_subspace"
        and projected["off"]["finite_gradient"]
        and projected["on"]["finite_gradient"]
        and projected_pair["relative_l2"] is not None
        and projected_pair["relative_l2"] <= TRUNCATED_GRAD_PAIR_TOL
    )
    return {
        "bsz": case.bsz,
        "cutoff": case.cutoff,
        "depth": case.depth,
        "family": case.family,
        "max_bond": case.max_bond,
        "name": case.name,
        "n_qubits": case.n_qubits,
        "passed": bool(passed),
        "projected_pair": projected_pair,
        "projected_trials": {
            label: _serialize_gradient_trial(trial)
            for label, trial in projected.items()
        },
        "refusal_trials": {
            label: _serialize_gradient_trial(trial)
            for label, trial in refuse.items()
        },
        "truncated": True,
    }


def _build_performance_circuit(
    case: PerformanceCase,
    *,
    device: torch.device,
) -> tuple[Any, list[GateSpec]]:
    gates = _build_gate_specs(
        case.n_qubits,
        case.depth,
        family=case.family,
    )
    if case.construction == "public":
        if case.bsz == 1:
            circuit = _build_symbolic_circuit(
                case.n_qubits,
                gates,
                device=device,
            )
        else:
            circuit = _build_public_circuit(
                case.n_qubits,
                gates,
                bsz=case.bsz,
                param_mode="scalar",
                device=device,
            )
    elif case.construction == "prebuilt":
        matrices = _materialize_gate_matrices(gates, device=device)
        circuit = _build_prebuilt_circuit(
            case.n_qubits,
            gates,
            matrices,
            bsz=case.bsz,
            device=device,
        )
    else:
        raise ValueError(f"unsupported construction {case.construction!r}")
    return circuit, gates


def _stats_delta(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, int | float]:
    delta: dict[str, int | float] = {}
    for key, value in after.items():
        previous = before.get(key, 0)
        if isinstance(value, (int, float)) and isinstance(
            previous, (int, float)
        ):
            delta[key] = value - previous
    return delta


def _measure_performance_case(
    case: PerformanceCase,
    *,
    device: torch.device,
    device_index: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be non-negative and repeats must be positive")
    expected_absorb = _parse_flag(os.environ.get(ABSORB_ENV))
    circuit, _ = _build_performance_circuit(case, device=device)
    reset_site_kernel_stats()
    reset_mps_svd_fallback_stats()

    with _flagquantum_backend(case.backend), torch.no_grad():
        torch.cuda.synchronize(device_index)
        started = time.perf_counter_ns()
        state = fqmps.run_mps(
            circuit,
            device=device,
            dtype=torch.complex64,
            max_bond=case.max_bond,
            cutoff=0.0,
        )
        torch.cuda.synchronize(device_index)
        cold_ms = (time.perf_counter_ns() - started) / 1e6

        for _ in range(warmup):
            state = fqmps.run_mps(
                circuit,
                device=device,
                dtype=torch.complex64,
                max_bond=case.max_bond,
                cutoff=0.0,
            )
        torch.cuda.synchronize(device_index)
        warmup_site_stats = site_kernel_stats()
        warmup_fallback_stats = mps_svd_fallback_stats()

        timed_before_site = site_kernel_stats()
        timed_before_fallback = mps_svd_fallback_stats()
        samples_ms: list[float] = []
        last_state = state
        for _ in range(repeats):
            torch.cuda.synchronize(device_index)
            started = time.perf_counter_ns()
            last_state = fqmps.run_mps(
                circuit,
                device=device,
                dtype=torch.complex64,
                max_bond=case.max_bond,
                cutoff=0.0,
            )
            torch.cuda.synchronize(device_index)
            samples_ms.append(
                (time.perf_counter_ns() - started) / 1e6
            )
        timed_site_stats = site_kernel_stats()
        timed_fallback_stats = mps_svd_fallback_stats()

    if _parse_flag(os.environ.get(ABSORB_ENV)) != expected_absorb:
        raise RuntimeError("performance measurement changed the absorption setting")

    return {
        "backend": case.backend,
        "bsz": case.bsz,
        "cold_ms": cold_ms,
        "construction": case.construction,
        "depth": case.depth,
        "family": case.family,
        "max_bond": case.max_bond,
        "n_qubits": case.n_qubits,
        "name": case.name,
        "p50_ms": _percentile(samples_ms, 0.5),
        "p90_ms": _percentile(samples_ms, 0.9),
        "repeats": repeats,
        "samples_ms": samples_ms,
        "timed_fallback_stats_delta": _stats_delta(
            timed_before_fallback,
            timed_fallback_stats,
        ),
        "timed_site_kernel_stats_delta": _stats_delta(
            timed_before_site,
            timed_site_stats,
        ),
        "program": _program_stats_from_circuit(circuit),
        "state_regions": {
            "eager_two_site_regions": int(last_state.eager_two_site_regions),
            "fixed_rank_qr_regions": int(last_state.fixed_rank_qr_regions),
            "local_swap_count": int(last_state.local_swap_count),
            "spatial_two_site_bucket_count": int(
                last_state.spatial_two_site_bucket_count
            ),
            "spatial_two_site_bucketed_gate_count": int(
                last_state.spatial_two_site_bucketed_gate_count
            ),
            "triton_one_site_regions": int(
                last_state.triton_one_site_regions
            ),
            "triton_two_site_regions": int(
                last_state.triton_two_site_regions
            ),
        },
        "total_ms": float(sum(samples_ms)),
        "warmup": warmup,
        "warmup_fallback_stats": warmup_fallback_stats,
        "warmup_site_kernel_stats": warmup_site_stats,
    }


def _performance_cases(perf_set: str) -> tuple[PerformanceCase, ...]:
    if perf_set == "none":
        return ()
    if perf_set == "core":
        return CORE_PERF_CASES
    if perf_set == "extended":
        return EXTENDED_PERF_CASES
    raise ValueError(f"unsupported performance set {perf_set!r}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/mps-one-site-absorb-check.json"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--perf-set",
        choices=("core", "extended", "none"),
        default="core",
    )
    parser.add_argument("--perf-warmup", type=int, default=3)
    parser.add_argument("--perf-repeats", type=int, default=10)
    parser.add_argument("--skip-perf", action="store_true")
    parser.add_argument("--skip-correctness", action="store_true")
    parser.add_argument("--skip-integrated", action="store_true")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the one-site absorption check")
    device = torch.device(args.device)
    device_index = 0 if device.index is None else int(device.index)
    if device.type != "cuda":
        raise SystemExit("--device must select a CUDA device")

    compile_records, compile_failures = _compile_checks()

    performance_cases = (
        ()
        if args.skip_perf
        else _performance_cases(args.perf_set)
    )
    performance_records = [
        _measure_performance_case(
            case,
            device=device,
            device_index=device_index,
            warmup=args.perf_warmup,
            repeats=args.perf_repeats,
        )
        for case in performance_cases
    ]

    exact_records: list[dict[str, Any]] = []
    integrated_records: list[dict[str, Any]] = []
    truncation_records: list[dict[str, Any]] = []
    gradient_records: list[dict[str, Any]] = []
    if not args.skip_correctness:
        exact_records = [
            _evaluate_exact_case(
                case,
                device=device,
                require_triton_route=False,
            )
            for case in EXACT_CASES
        ]
        if not args.skip_integrated:
            integrated_records = [
                _evaluate_exact_case(
                    case,
                    device=device,
                    require_triton_route=case.backend == "fq-triton",
                )
                for case in INTEGRATED_CASES
            ]
        truncation_records = [
            _evaluate_truncation_case(case, device=device)
            for case in TRUNCATION_CASES
        ]
        gradient_records = [
            _evaluate_gradient_case(case, device=device)
            for case in GRADIENT_CASES
        ]

    correctness_records = (
        exact_records
        + integrated_records
        + truncation_records
        + gradient_records
    )
    correctness_failures = sum(
        not bool(record["passed"]) for record in correctness_records
    )
    payload = {
        "compile_checks": {
            "failures": compile_failures,
            "records": compile_records,
        },
        "environment": _environment(device_index),
        "exact_records": exact_records,
        "gradient_records": gradient_records,
        "integrated_records": integrated_records,
        "performance_records": performance_records,
        "schema": SCHEMA,
        "summary": {
            "compile_failures": compile_failures,
            "correctness_failures": correctness_failures,
            "performance_cases": len(performance_records),
            "total_failures": compile_failures + correctness_failures,
        },
        "truncation_records": truncation_records,
    }
    _write_json(args.output, payload)
    print(
        json.dumps(
            {
                "environment": payload["environment"],
                "output": str(args.output),
                "summary": payload["summary"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 1 if payload["summary"]["total_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
