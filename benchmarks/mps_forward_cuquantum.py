#!/usr/bin/env python3
"""Benchmark single-GPU pure-forward MPS execution against cuQuantum.

The benchmark fixes the shape matrix, timing boundary, validation matrix, and
evidence schema in a checked-in manifest. Both FlagQuantum and cuQuantum are
measured under two explicit gate-construction profiles:

* ``public``: FlagQuantum constructs gate matrices inside ``run_mps``; the
  cuQuantum caller constructs equivalently shaped CUDA operands inside the
  timed call before applying them through ``NetworkState``.
* ``prebuilt``: both sides receive CUDA complex64 gate tensors prepared before
  timing.

The comparison target is ``cuquantum.tensornet.experimental`` MPS execution
through ``NetworkState``, ``apply_tensor_operator``, and
``compute_output_state``. The strict baseline is ``gesvd`` with
``blocking=True``. Additional cuQuantum driver/blocking configurations are
available as an explicit scan and continue to use the public API.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shlex
import socket
import statistics
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

RUN_SCHEMA = "flagquantum.benchmark.mps_forward_cuquantum.v1"
EVIDENCE_SCHEMA = (
    "flagquantum.benchmark.mps_forward_cuquantum.evidence.v1"
)
DIAGNOSTIC_SCHEMA = (
    "flagquantum.benchmark.mps_forward_cuquantum.diagnostic.v1"
)
MANIFEST_SCHEMA = (
    "flagquantum.benchmark.mps_forward_cuquantum.manifest.v1"
)
BENCHMARK_ID = "mps_forward_cuquantum"
RUNNER = "benchmarks/mps_forward_cuquantum.py"
DEFAULT_MANIFEST = (
    Path(__file__).resolve().parent
    / "manifests"
    / "mps_forward_cuquantum_v1.json"
)

FAMILIES = ("mixed", "tfim")
GATE_CONSTRUCTIONS = ("public", "prebuilt")
FLAGQUANTUM_BACKENDS = ("fq-eager", "fq-triton")
CUQUANTUM_ALGORITHMS = ("gesvd", "gesvdj", "gesvdp", "gesvdr")
CUQUANTUM_BLOCKING = (True, "auto")
SHAPE_MATRIX = (
    (8, 8, 16),
    (8, 32, 16),
    (12, 8, 32),
    (12, 32, 32),
    (12, 32, 64),
    (16, 8, 64),
    (16, 32, 64),
    (16, 32, 128),
)
VALIDATION_QUBITS = (2, 3, 4)
VALIDATION_DEPTH = 2
STRICT_CUQUANTUM = ("gesvd", True)
STRICT_CUQUANTUM_BACKEND = "cuquantum:gesvd:true"
EXECUTION_SEMANTICS = "single_device_pure_forward"


@dataclass(frozen=True)
class GateSpec:
    name: str
    wires: tuple[int, ...]
    theta: float | None = None


@dataclass(frozen=True)
class CuQuantumConfig:
    algorithm: str
    blocking: bool | str

    @property
    def backend_id(self) -> str:
        blocking_label = "true" if self.blocking is True else str(self.blocking)
        return f"cuquantum:{self.algorithm}:{blocking_label}"

    @property
    def is_strict(self) -> bool:
        return (
            self.algorithm == STRICT_CUQUANTUM[0]
            and self.blocking is STRICT_CUQUANTUM[1]
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "backend_id": self.backend_id,
            "blocking": self.blocking,
            "is_strict": self.is_strict,
        }


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _sequence(value: object, name: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def _load_json(path: Path) -> Mapping[str, Any]:
    return _mapping(json.loads(path.read_text(encoding="utf-8")), str(path))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _manifest_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _shape_matrix_from_manifest(manifest: Mapping[str, Any]) -> tuple[tuple[int, int, int], ...]:
    workload = _mapping(manifest.get("workload"), "manifest.workload")
    shapes = _sequence(
        workload.get("shape_matrix"), "manifest.workload.shape_matrix"
    )
    parsed: list[tuple[int, int, int]] = []
    for index, entry_value in enumerate(shapes):
        entry = _mapping(
            entry_value, f"manifest.workload.shape_matrix[{index}]"
        )
        parsed.append(
            (
                int(entry.get("n_qubits")),
                int(entry.get("depth")),
                int(entry.get("max_bond")),
            )
        )
    return tuple(parsed)


def _cuquantum_scan_from_manifest(
    manifest: Mapping[str, Any],
) -> tuple[CuQuantumConfig, ...]:
    execution = _mapping(
        manifest.get("execution_matrix"), "manifest.execution_matrix"
    )
    entries = _sequence(
        execution.get("cuquantum_scan"),
        "manifest.execution_matrix.cuquantum_scan",
    )
    parsed = tuple(
        CuQuantumConfig(
            algorithm=str(
                _mapping(
                    entry,
                    f"manifest.execution_matrix.cuquantum_scan[{index}]",
                ).get("algorithm")
            ),
            blocking=_normalize_blocking(
                _mapping(
                    entry,
                    f"manifest.execution_matrix.cuquantum_scan[{index}]",
                ).get("blocking")
            ),
        )
        for index, entry in enumerate(entries)
    )
    return parsed


def _normalize_blocking(value: object) -> bool | str:
    if value is True or value == "true":
        return True
    if value == "auto":
        return "auto"
    raise ValueError(f"unsupported cuQuantum blocking value {value!r}")


def validate_manifest(path: Path) -> Mapping[str, Any]:
    """Fail closed unless the checked-in benchmark protocol is unchanged."""

    manifest = _load_json(path)
    expected_top = {
        "schema": MANIFEST_SCHEMA,
        "benchmark": BENCHMARK_ID,
        "evidence_class": "local_non_release",
        "non_release_evidence": True,
        "release_gate_allowed": False,
        "scalability_claim_allowed": False,
        "training_claim_allowed": False,
    }
    for field, expected in expected_top.items():
        if manifest.get(field) != expected:
            raise ValueError(
                f"manifest field {field!r} must equal {expected!r}"
            )
    scope = _mapping(manifest.get("scope"), "manifest.scope")
    if (
        scope.get("execution_semantics") != EXECUTION_SEMANTICS
        or scope.get("distribution_semantics") != EXECUTION_SEMANTICS
    ):
        raise ValueError("manifest scope must remain single-device pure forward")

    workload = _mapping(manifest.get("workload"), "manifest.workload")
    if tuple(workload.get("families", ())) != FAMILIES:
        raise ValueError("manifest families changed")
    if workload.get("dtype") != "complex64":
        raise ValueError("manifest dtype must remain complex64")
    if workload.get("batch_size") != 1:
        raise ValueError("manifest batch_size must remain 1")
    if workload.get("cutoff") != 0.0:
        raise ValueError("manifest cutoff must remain 0.0")
    if _shape_matrix_from_manifest(manifest) != SHAPE_MATRIX:
        raise ValueError("manifest shape matrix does not match the frozen matrix")

    execution = _mapping(
        manifest.get("execution_matrix"), "manifest.execution_matrix"
    )
    if (
        tuple(execution.get("gate_constructions", ()))
        != GATE_CONSTRUCTIONS
    ):
        raise ValueError("manifest gate construction matrix changed")
    if (
        tuple(execution.get("flagquantum_backends", ()))
        != FLAGQUANTUM_BACKENDS
    ):
        raise ValueError("manifest FlagQuantum backend matrix changed")
    strict = _mapping(
        execution.get("cuquantum_strict"),
        "manifest.execution_matrix.cuquantum_strict",
    )
    if (
        strict.get("algorithm") != STRICT_CUQUANTUM[0]
        or _normalize_blocking(strict.get("blocking")) != STRICT_CUQUANTUM[1]
    ):
        raise ValueError("manifest cuQuantum strict baseline changed")
    expected_scan = tuple(
        CuQuantumConfig(algorithm, blocking)
        for algorithm in CUQUANTUM_ALGORITHMS
        for blocking in CUQUANTUM_BLOCKING
    )
    if _cuquantum_scan_from_manifest(manifest) != expected_scan:
        raise ValueError("manifest cuQuantum scan matrix changed")

    validation = _mapping(
        execution.get("validation"),
        "manifest.execution_matrix.validation",
    )
    if tuple(validation.get("families", ())) != ("mixed",):
        raise ValueError("manifest validation families changed")
    if tuple(validation.get("n_qubits", ())) != VALIDATION_QUBITS:
        raise ValueError("manifest validation qubits changed")
    if validation.get("depth") != VALIDATION_DEPTH:
        raise ValueError("manifest validation depth changed")
    tolerance = validation.get("max_relative_l2_to_dense")
    if not isinstance(tolerance, (int, float)) or tolerance <= 0:
        raise ValueError("manifest validation tolerance must be positive")

    measurement = _mapping(
        manifest.get("measurement"), "manifest.measurement"
    )
    expected_measurement = {
        "clock": "time.perf_counter_ns",
        "synchronization": (
            "torch.cuda.synchronize after output materialization"
        ),
        "warmup": 3,
        "repeats": 10,
        "required_independent_runs": 2,
    }
    for field, expected in expected_measurement.items():
        if measurement.get(field) != expected:
            raise ValueError(
                f"manifest measurement field {field!r} must equal {expected!r}"
            )
    return manifest


def _manifest_lists(
    manifest: Mapping[str, Any],
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[tuple[int, int, int], ...],
    tuple[CuQuantumConfig, ...],
    tuple[int, ...],
    int,
    float,
    int,
    int,
    int,
]:
    workload = _mapping(manifest["workload"], "manifest.workload")
    execution = _mapping(
        manifest["execution_matrix"], "manifest.execution_matrix"
    )
    validation = _mapping(
        execution["validation"], "manifest.execution_matrix.validation"
    )
    measurement = _mapping(
        manifest["measurement"], "manifest.measurement"
    )
    return (
        tuple(str(item) for item in workload["families"]),
        tuple(str(item) for item in execution["gate_constructions"]),
        _shape_matrix_from_manifest(manifest),
        _cuquantum_scan_from_manifest(manifest),
        tuple(int(item) for item in validation["n_qubits"]),
        int(validation["depth"]),
        float(validation["max_relative_l2_to_dense"]),
        int(measurement["warmup"]),
        int(measurement["repeats"]),
        int(measurement["required_independent_runs"]),
    )


def _resolve_cuquantum_configs(
    value: str,
    manifest: Mapping[str, Any],
) -> tuple[CuQuantumConfig, ...]:
    execution = _mapping(
        manifest["execution_matrix"], "manifest.execution_matrix"
    )
    allowed = set(_cuquantum_scan_from_manifest(manifest))
    if value == "baseline":
        return (CuQuantumConfig(*STRICT_CUQUANTUM),)
    if value == "all":
        return tuple(
            sorted(
                allowed,
                key=lambda item: (
                    0 if item.is_strict else 1,
                    CUQUANTUM_ALGORITHMS.index(item.algorithm),
                    _blocking_label(item.blocking),
                ),
            )
        )
    requested = [part.strip() for part in value.split(",") if part.strip()]
    if not requested:
        raise ValueError("cuQuantum configuration list must not be empty")
    configs: list[CuQuantumConfig] = [CuQuantumConfig(*STRICT_CUQUANTUM)]
    for item in requested:
        pieces = item.split(":")
        if len(pieces) != 2:
            raise ValueError(
                f"invalid cuQuantum configuration {item!r}; "
                "use algorithm:true or algorithm:auto"
            )
        config = CuQuantumConfig(
            pieces[0], _normalize_blocking(pieces[1])
        )
        if config not in allowed:
            raise ValueError(
                f"cuQuantum configuration {config.backend_id!r} is not in "
                "the frozen manifest scan"
            )
        if config not in configs:
            configs.append(config)
    return tuple(configs)


def _blocking_label(value: bool | str) -> str:
    return "true" if value is True else str(value)


def _angle(n_qubits: int, depth: int, qubit: int, slot: int) -> float:
    value = math.sin(
        0.37 * (qubit + 1)
        + 0.19 * (depth + 1)
        + 0.71 * (slot + 1)
    )
    return float(0.23 * value)


def _build_gate_specs(
    n_qubits: int,
    depth: int,
    *,
    family: str,
) -> list[GateSpec]:
    gates: list[GateSpec] = []
    for layer in range(depth):
        for qubit in range(n_qubits):
            gates.append(
                GateSpec(
                    "ry",
                    (qubit,),
                    _angle(n_qubits, layer * 4 + 0, qubit, 0),
                )
            )
        if family == "tfim":
            parity = layer % 2
            for qubit in range(parity, n_qubits - 1, 2):
                gates.append(
                    GateSpec(
                        "rxx",
                        (qubit, qubit + 1),
                        _angle(n_qubits, layer * 4 + 1, qubit, 1),
                    )
                )
            for qubit in range(n_qubits):
                gates.append(
                    GateSpec(
                        "rz",
                        (qubit,),
                        _angle(n_qubits, layer * 4 + 2, qubit, 2),
                    )
                )
            parity = 1 - parity
            for qubit in range(parity, n_qubits - 1, 2):
                gates.append(
                    GateSpec(
                        "rxx",
                        (qubit, qubit + 1),
                        _angle(n_qubits, layer * 4 + 3, qubit, 3),
                    )
                )
        elif family == "mixed":
            parity = layer % 2
            for qubit in range(parity, n_qubits - 1, 2):
                gates.append(GateSpec("cx", (qubit, qubit + 1)))
            for qubit in range(n_qubits):
                gates.append(
                    GateSpec(
                        "rz",
                        (qubit,),
                        _angle(n_qubits, layer * 4 + 2, qubit, 2),
                    )
                )
            parity = 1 - parity
            for qubit in range(parity, n_qubits - 1, 2):
                gates.append(
                    GateSpec(
                        "rxx",
                        (qubit, qubit + 1),
                        _angle(n_qubits, layer * 4 + 3, qubit, 3),
                    )
                )
        else:
            raise ValueError(f"unknown gate family {family!r}")
    return gates


def _single_qubit_matrix(name: str, theta: float) -> torch.Tensor:
    half = theta / 2.0
    c = math.cos(half)
    s = math.sin(half)
    if name == "ry":
        values = [[c, -s], [s, c]]
    elif name == "rz":
        values = [
            [complex(math.cos(-half), math.sin(-half)), 0.0],
            [0.0, complex(math.cos(half), math.sin(half))],
        ]
    else:
        raise ValueError(name)
    return torch.tensor(values, dtype=torch.complex128)


def _gate_matrix(spec: GateSpec) -> torch.Tensor:
    if spec.name in {"ry", "rz"}:
        assert spec.theta is not None
        return _single_qubit_matrix(spec.name, spec.theta)
    if spec.name == "cx":
        return torch.tensor(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 1, 0],
            ],
            dtype=torch.complex128,
        )
    if spec.name == "rxx":
        assert spec.theta is not None
        half = spec.theta / 2.0
        c = math.cos(half)
        s = math.sin(half)
        neg_i_s = complex(0.0, -s)
        return torch.tensor(
            [
                [c, 0, 0, neg_i_s],
                [0, c, neg_i_s, 0],
                [0, neg_i_s, c, 0],
                [neg_i_s, 0, 0, c],
            ],
            dtype=torch.complex128,
        )
    raise ValueError(spec.name)


def _materialize_gate_matrices(
    gates: Sequence[GateSpec],
    *,
    device: torch.device,
) -> list[torch.Tensor]:
    return [
        _gate_matrix(spec).to(device=device, dtype=torch.complex64).contiguous()
        for spec in gates
    ]


def _as_cuquantum_operands(
    matrices: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    operands: list[torch.Tensor] = []
    for matrix in matrices:
        if int(matrix.numel()) == 16:
            operands.append(matrix.reshape(2, 2, 2, 2).contiguous())
        else:
            operands.append(matrix.contiguous())
    return operands


def _cuquantum_operands(
    gates: Sequence[GateSpec],
    *,
    device: torch.device,
) -> list[torch.Tensor]:
    return _as_cuquantum_operands(
        _materialize_gate_matrices(gates, device=device)
    )


def _build_symbolic_circuit(
    n_qubits: int,
    gates: Sequence[GateSpec],
    *,
    device: torch.device,
) -> Any:
    import flagquantum as fq

    circuit = fq.Circuit(n_qubits, device=device, dtype=torch.complex64)
    for gate in gates:
        if gate.name == "cx":
            circuit.cx(*gate.wires)
        else:
            theta = torch.tensor(
                gate.theta, device=device, dtype=torch.float32
            )
            getattr(circuit, gate.name)(*gate.wires, theta=theta)
    return circuit


def _build_prebuilt_circuit(
    n_qubits: int,
    gates: Sequence[GateSpec],
    matrices: Sequence[torch.Tensor],
    *,
    bsz: int = 1,
    device: torch.device,
) -> Any:
    import flagquantum as fq

    circuit = fq.Circuit(
        n_qubits,
        bsz=bsz,
        device=device,
        dtype=torch.complex64,
    )
    for gate, matrix in zip(gates, matrices, strict=True):
        circuit.any(
            *gate.wires,
            matrix=matrix,
            name=f"prebuilt_{gate.name}",
        )
    return circuit


def _dense_reference(
    n_qubits: int,
    gates: Sequence[GateSpec],
) -> torch.Tensor:
    state = torch.zeros((2,) * n_qubits, dtype=torch.complex128)
    state[(0,) * n_qubits] = 1
    axes = list(range(n_qubits))
    for spec in gates:
        width = len(spec.wires)
        matrix = _gate_matrix(spec).reshape((2,) * (2 * width))
        state = torch.tensordot(
            matrix,
            state,
            dims=(
                list(range(width, 2 * width)),
                list(spec.wires),
            ),
        )
        current_axes = list(spec.wires) + [
            axis for axis in axes if axis not in spec.wires
        ]
        permutation = [current_axes.index(axis) for axis in axes]
        state = state.permute(permutation)
    return state.reshape(-1)


def _pkn_dense_on_cpu(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    detached = [tensor.detach().cpu() for tensor in tensors]
    state = detached[0]
    if state.ndim == 4 and int(state.shape[0]) == 1:
        state = state[0]
    for tensor in detached[1:]:
        if tensor.ndim == 4 and int(tensor.shape[0]) == 1:
            tensor = tensor[0]
        state = torch.tensordot(state, tensor, dims=([-1], [0]))
    return state.reshape(-1).to(torch.complex64)


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    denominator = torch.linalg.vector_norm(expected)
    if float(denominator) == 0.0:
        return float(torch.linalg.vector_norm(actual))
    return float(
        torch.linalg.vector_norm(actual - expected) / denominator
    )


@contextmanager
def _flagquantum_backend(backend: str) -> Iterator[None]:
    if backend not in FLAGQUANTUM_BACKENDS:
        raise ValueError(f"unsupported FlagQuantum backend {backend!r}")
    value = "1" if backend == "fq-triton" else "0"
    names = ("FQ_TRITON_MPS_TWO_SITE", "FQ_TRITON_MPS_ONE_SITE")
    previous = {name: os.environ.get(name) for name in names}
    for name in names:
        os.environ[name] = value
    try:
        yield
    finally:
        for name, old_value in previous.items():
            if old_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old_value


def _execute_flagquantum(
    circuit: Any,
    *,
    n_qubits: int,
    max_bond: int | None,
    cutoff: float,
    device: torch.device,
    device_index: int,
) -> tuple[Any, ...]:
    import flagquantum.simulation.mps as fqmps

    with torch.no_grad():
        state = fqmps.run_mps(
            circuit,
            device=device,
            dtype=torch.complex64,
            max_bond=max_bond,
            cutoff=cutoff,
        )
        torch.cuda.synchronize(device_index)
    return (state,)


def _execute_cuquantum(
    n_qubits: int,
    operands: Sequence[torch.Tensor] | None,
    gates: Sequence[GateSpec] | None,
    wires: Sequence[tuple[int, ...]],
    *,
    max_extent: int | None,
    device: torch.device,
    device_index: int,
    config: CuQuantumConfig,
) -> tuple[Any, ...]:
    from cuquantum.tensornet import ExecutionCUDA, NetworkOptions
    from cuquantum.tensornet.experimental import MPSConfig, NetworkState

    materialized = (
        operands
        if operands is not None
        else _cuquantum_operands(gates or (), device=device)
    )
    network_config = MPSConfig(
        max_extent=max_extent,
        algorithm=config.algorithm,
        canonical_center=None,
        abs_cutoff=None,
        rel_cutoff=None,
        discarded_weight_cutoff=None,
    )
    state = NetworkState(
        [2] * n_qubits,
        dtype="complex64",
        config=network_config,
        options=NetworkOptions(blocking=config.blocking),
        execution=ExecutionCUDA(device_id=device_index),
    )
    try:
        with torch.no_grad():
            for gate_wires, operand in zip(
                wires, materialized, strict=True
            ):
                state.apply_tensor_operator(
                    list(gate_wires),
                    operand,
                    unitary=True,
                    gradient=False,
                )
            outputs = tuple(state.compute_output_state())
            torch.cuda.synchronize(device_index)
    except Exception:
        state.free()
        raise
    return (state, outputs, materialized)


def _release_execution(
    backend: str,
    execution: tuple[Any, ...],
) -> None:
    if backend.startswith("cuquantum:"):
        state = execution[0]
        state.free()


def _describe_flagquantum(
    execution: tuple[Any, ...],
    *,
    capture: bool,
) -> tuple[list[torch.Tensor] | None, dict[str, Any]]:
    state = execution[0]
    metadata = {
        "bond_dims": [int(value) for value in state.bond_dims],
        "eager_two_site_regions": int(state.eager_two_site_regions),
        "max_bond_reached": int(state.max_bond),
        "parameter_count": int(state.parameter_count),
        "spatial_two_site_bucket_count": int(
            state.spatial_two_site_bucket_count
        ),
        "spatial_two_site_bucketed_gate_count": int(
            state.spatial_two_site_bucketed_gate_count
        ),
        "triton_one_site_regions": int(state.triton_one_site_regions),
        "triton_two_site_regions": int(state.triton_two_site_regions),
        "truncation_error_count": len(state.truncation_errors),
    }
    captured = (
        [tensor.detach().cpu().clone() for tensor in state.tensors]
        if capture
        else None
    )
    return captured, metadata


def _describe_cuquantum(
    execution: tuple[Any, ...],
    *,
    capture: bool,
) -> tuple[list[torch.Tensor] | None, dict[str, Any]]:
    _, outputs, _ = execution
    tensors = [torch.as_tensor(output) for output in outputs]
    shapes = [list(map(int, tensor.shape)) for tensor in tensors]
    metadata = {
        "max_bond_reached": max(
            (shape[-1] for shape in shapes[:-1]), default=1
        ),
        "output_shapes": shapes,
        "parameter_count": int(
            sum(math.prod(shape) for shape in shapes)
        ),
    }
    captured = (
        [tensor.detach().cpu().clone() for tensor in tensors]
        if capture
        else None
    )
    return captured, metadata


def _describe_execution(
    backend: str,
    execution: tuple[Any, ...],
    *,
    capture: bool,
) -> tuple[list[torch.Tensor] | None, dict[str, Any]]:
    if backend in FLAGQUANTUM_BACKENDS:
        return _describe_flagquantum(execution, capture=capture)
    return _describe_cuquantum(execution, capture=capture)


def _percentile(samples: Sequence[float], fraction: float) -> float:
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def _measure(
    execute: Callable[[], tuple[Any, ...]],
    *,
    backend: str,
    warmup: int,
    repeats: int,
) -> tuple[dict[str, Any], dict[str, Any], list[torch.Tensor]]:
    started = time.perf_counter_ns()
    execution = execute()
    cold_seconds = (time.perf_counter_ns() - started) / 1e9
    _release_execution(backend, execution)
    del execution

    for _ in range(warmup):
        execution = execute()
        _release_execution(backend, execution)
        del execution
    torch.cuda.synchronize()

    execution = execute()
    try:
        captured, metadata = _describe_execution(
            backend, execution, capture=True
        )
    finally:
        _release_execution(backend, execution)
        del execution
    assert captured is not None

    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        execution = execute()
        samples.append((time.perf_counter_ns() - started) / 1e9)
        _release_execution(backend, execution)
        del execution
    torch.cuda.synchronize()

    timing = {
        "cold_seconds": cold_seconds,
        "max_seconds": max(samples),
        "median_seconds": statistics.median(samples),
        "min_seconds": min(samples),
        "p90_seconds": _percentile(samples, 0.9),
        "repeats": repeats,
        "samples_seconds": samples,
    }
    return timing, metadata, captured


def _validate_dense(
    *,
    device: torch.device,
    device_index: int,
    configurations: Sequence[str],
    cuquantum_configs: Sequence[CuQuantumConfig],
    validation_qubits: Sequence[int],
    validation_depth: int,
    tolerance: float,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for n_qubits in validation_qubits:
        gates = _build_gate_specs(
            n_qubits, validation_depth, family="mixed"
        )
        reference = _dense_reference(n_qubits, gates)
        wires = [gate.wires for gate in gates]
        full_rank = 2 ** (n_qubits // 2)
        for construction in configurations:
            if construction == "prebuilt":
                matrices = _materialize_gate_matrices(
                    gates, device=device
                )
                circuit = _build_prebuilt_circuit(
                    n_qubits,
                    gates,
                    matrices,
                    device=device,
                )
                operands: Sequence[torch.Tensor] | None = (
                    _as_cuquantum_operands(matrices)
                )
            else:
                circuit = _build_symbolic_circuit(
                    n_qubits, gates, device=device
                )
                operands = None

            for backend in FLAGQUANTUM_BACKENDS:
                with _flagquantum_backend(backend):
                    execution = _execute_flagquantum(
                        circuit,
                        n_qubits=n_qubits,
                        max_bond=full_rank,
                        cutoff=0.0,
                        device=device,
                        device_index=device_index,
                    )
                try:
                    captured, metadata = _describe_execution(
                        backend, execution, capture=True
                    )
                finally:
                    _release_execution(backend, execution)
                    del execution
                assert captured is not None
                dense = _pkn_dense_on_cpu(captured)
                error = _relative_l2(dense, reference)
                if not math.isfinite(error) or error > tolerance:
                    raise RuntimeError(
                        f"{backend} {construction} validation failed for "
                        f"n_qubits={n_qubits}: relative_l2={error}"
                    )
                records.append(
                    {
                        "backend": backend,
                        "dense_norm": float(
                            torch.linalg.vector_norm(dense)
                        ),
                        "depth": validation_depth,
                        "family": "mixed",
                        "gate_construction": construction,
                        "gate_count": len(gates),
                        "metadata": metadata,
                        "n_qubits": n_qubits,
                        "relative_l2_to_dense": error,
                    }
                )

            for config in cuquantum_configs:
                backend = config.backend_id
                execution = _execute_cuquantum(
                    n_qubits,
                    operands,
                    gates if construction == "public" else None,
                    wires,
                    max_extent=full_rank,
                    device=device,
                    device_index=device_index,
                    config=config,
                )
                try:
                    captured, metadata = _describe_execution(
                        backend, execution, capture=True
                    )
                finally:
                    _release_execution(backend, execution)
                    del execution
                assert captured is not None
                dense = _pkn_dense_on_cpu(captured)
                error = _relative_l2(dense, reference)
                if not math.isfinite(error) or error > tolerance:
                    raise RuntimeError(
                        f"{backend} {construction} validation failed for "
                        f"n_qubits={n_qubits}: relative_l2={error}"
                    )
                records.append(
                    {
                        "backend": backend,
                        "cuquantum_algorithm": config.algorithm,
                        "cuquantum_blocking": config.blocking,
                        "dense_norm": float(
                            torch.linalg.vector_norm(dense)
                        ),
                        "depth": validation_depth,
                        "family": "mixed",
                        "gate_construction": construction,
                        "gate_count": len(gates),
                        "metadata": metadata,
                        "n_qubits": n_qubits,
                        "relative_l2_to_dense": error,
                    }
                )
    return records


def _benchmark_record(
    *,
    family: str,
    construction: str,
    n_qubits: int,
    depth: int,
    max_bond: int,
    device: torch.device,
    device_index: int,
    cuquantum_configs: Sequence[CuQuantumConfig],
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    gates = _build_gate_specs(n_qubits, depth, family=family)
    wires = [gate.wires for gate in gates]
    if construction == "prebuilt":
        matrices = _materialize_gate_matrices(gates, device=device)
        circuit = _build_prebuilt_circuit(
            n_qubits, gates, matrices, device=device
        )
        cuquantum_operands: Sequence[torch.Tensor] | None = (
            _as_cuquantum_operands(matrices)
        )
    else:
        circuit = _build_symbolic_circuit(
            n_qubits, gates, device=device
        )
        cuquantum_operands = None

    backend_results: dict[str, dict[str, Any]] = {}
    dense_outputs: dict[str, torch.Tensor] = {}
    for backend in FLAGQUANTUM_BACKENDS:
        with _flagquantum_backend(backend):
            timing, metadata, captured = _measure(
                lambda: _execute_flagquantum(
                    circuit,
                    n_qubits=n_qubits,
                    max_bond=max_bond,
                    cutoff=0.0,
                    device=device,
                    device_index=device_index,
                ),
                backend=backend,
                warmup=warmup,
                repeats=repeats,
            )
        dense = _pkn_dense_on_cpu(captured)
        dense_outputs[backend] = dense
        timing["gate_construction"] = construction
        timing["metadata"] = metadata
        timing["output_norm"] = float(torch.linalg.vector_norm(dense))
        backend_results[backend] = timing

    for config in cuquantum_configs:
        backend = config.backend_id
        timing, metadata, captured = _measure(
            lambda operands=cuquantum_operands,
            config=config: _execute_cuquantum(
                n_qubits,
                operands,
                gates if operands is None else None,
                wires,
                max_extent=max_bond,
                device=device,
                device_index=device_index,
                config=config,
            ),
            backend=backend,
            warmup=warmup,
            repeats=repeats,
        )
        dense = _pkn_dense_on_cpu(captured)
        dense_outputs[backend] = dense
        timing["cuquantum_algorithm"] = config.algorithm
        timing["cuquantum_blocking"] = config.blocking
        timing["gate_construction"] = construction
        timing["metadata"] = metadata
        timing["output_norm"] = float(torch.linalg.vector_norm(dense))
        backend_results[backend] = timing

    strict_dense = dense_outputs[STRICT_CUQUANTUM_BACKEND]
    for backend, result in backend_results.items():
        if backend != STRICT_CUQUANTUM_BACKEND:
            result["relative_l2_to_strict_cuquantum"] = _relative_l2(
                dense_outputs[backend], strict_dense
            )

    cuquantum_backend_ids = [
        config.backend_id for config in cuquantum_configs
    ]
    best_cuquantum_backend = min(
        cuquantum_backend_ids,
        key=lambda backend: backend_results[backend]["median_seconds"],
    )
    best_cuquantum_median = backend_results[best_cuquantum_backend][
        "median_seconds"
    ]
    strict_median = backend_results[STRICT_CUQUANTUM_BACKEND][
        "median_seconds"
    ]
    for result in backend_results.values():
        median_seconds = result["median_seconds"]
        result["speedup_vs_strict_cuquantum"] = (
            strict_median / median_seconds
        )
        result["speedup_vs_best_cuquantum"] = (
            best_cuquantum_median / median_seconds
        )

    return {
        "backends": backend_results,
        "best_cuquantum_backend_id": best_cuquantum_backend,
        "best_cuquantum_median_seconds": best_cuquantum_median,
        "depth": depth,
        "family": family,
        "flagquantum_triton_speedup_over_eager": (
            backend_results["fq-eager"]["median_seconds"]
            / backend_results["fq-triton"]["median_seconds"]
        ),
        "gate_construction": construction,
        "max_bond": max_bond,
        "n_qubits": n_qubits,
        "operation_count": len(gates),
    }


def _git_value(repo: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ("git", *args),
            cwd=repo,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _gpu_uuid(device_index: int) -> str | None:
    properties = torch.cuda.get_device_properties(device_index)
    value = getattr(properties, "uuid", None)
    if value is not None:
        return str(value)
    try:
        output = subprocess.check_output(
            (
                "nvidia-smi",
                "--query-gpu=uuid",
                "--format=csv,noheader",
                "-i",
                str(device_index),
            ),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return output or None


def collect_run(
    args: argparse.Namespace,
    manifest: Mapping[str, Any],
    manifest_path: Path,
) -> dict[str, Any]:
    """Execute the fixed matrix once and return a raw run payload."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the MPS forward benchmark")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise RuntimeError("the MPS forward benchmark requires a CUDA device")
    device_index = (
        torch.cuda.current_device()
        if device.index is None
        else int(device.index)
    )
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)

    (
        manifest_families,
        manifest_constructions,
        shape_matrix,
        manifest_scan,
        validation_qubits,
        validation_depth,
        validation_tolerance,
        warmup,
        repeats,
        _,
    ) = _manifest_lists(manifest)
    del manifest_scan

    families = (
        manifest_families
        if args.family == "all"
        else (args.family,)
    )
    constructions = (
        manifest_constructions
        if args.gate_construction == "both"
        else (args.gate_construction,)
    )
    cuquantum_configs = _resolve_cuquantum_configs(
        args.cuquantum_config, manifest
    )

    validation = _validate_dense(
        device=device,
        device_index=device_index,
        configurations=constructions,
        cuquantum_configs=cuquantum_configs,
        validation_qubits=validation_qubits,
        validation_depth=validation_depth,
        tolerance=validation_tolerance,
    )
    total_records = (
        len(families) * len(constructions) * len(shape_matrix)
    )
    records: list[dict[str, Any]] = []
    for family in families:
        for construction in constructions:
            for n_qubits, depth, max_bond in shape_matrix:
                if args.progress:
                    print(
                        f"[{len(records) + 1}/{total_records}] "
                        f"family={family} construction={construction} "
                        f"n_qubits={n_qubits} depth={depth} "
                        f"max_bond={max_bond}",
                        file=sys.stderr,
                        flush=True,
                    )
                records.append(
                    _benchmark_record(
                        family=family,
                        construction=construction,
                        n_qubits=n_qubits,
                        depth=depth,
                        max_bond=max_bond,
                        device=device,
                        device_index=device_index,
                        cuquantum_configs=cuquantum_configs,
                        warmup=warmup,
                        repeats=repeats,
                    )
                )

    try:
        import cuquantum

        cuquantum_version = cuquantum.__version__
    except ImportError:
        cuquantum_version = None
    try:
        import triton

        triton_version = triton.__version__
    except ImportError:
        triton_version = None

    properties = torch.cuda.get_device_properties(device_index)
    repo = args.repo.resolve()
    dirty_paths = (
        _git_value(repo, "status", "--short") or ""
    ).splitlines()
    session_label = args.session_label or f"session-{uuid.uuid4().hex[:12]}"
    measurement = _mapping(manifest["measurement"], "manifest.measurement")
    return {
        "benchmark": BENCHMARK_ID,
        "command": shlex.join(sys.argv),
        "configuration": {
            "batch_size": 1,
            "cutoff": 0.0,
            "cuquantum_configs": [
                config.as_dict() for config in cuquantum_configs
            ],
            "dtype": "complex64",
            "families": list(families),
            "flagquantum_backends": list(FLAGQUANTUM_BACKENDS),
            "gate_constructions": list(constructions),
            "manifest_sha256": _manifest_sha256(manifest_path),
            "shape_matrix": [
                {
                    "depth": depth,
                    "max_bond": max_bond,
                    "n_qubits": n_qubits,
                }
                for n_qubits, depth, max_bond in shape_matrix
            ],
        },
        "environment": {
            "cuda_runtime": torch.version.cuda,
            "cuquantum": cuquantum_version,
            "device": str(device),
            "gpu": properties.name,
            "gpu_total_memory_bytes": int(properties.total_memory),
            "gpu_uuid": _gpu_uuid(device_index),
            "host_label": args.host_label,
            "hostname": platform.node(),
            "python": platform.python_version(),
            "reported_hostname": socket.gethostname(),
            "torch": torch.__version__,
            "triton": triton_version,
        },
        "evidence_class": "local_non_release",
        "execution_semantics": EXECUTION_SEMANTICS,
        "distribution_semantics": EXECUTION_SEMANTICS,
        "measurement": {
            "cleanup_boundary": measurement["cleanup_boundary"],
            "clock": measurement["clock"],
            "repeats": repeats,
            "synchronization": measurement["synchronization"],
            "timed_boundary": measurement["timed_boundary"],
            "warmup": warmup,
        },
        "non_release_evidence": True,
        "provenance": {
            "benchmark_script": str(Path(__file__).resolve()),
            "code_revision": args.source_revision
            or _git_value(repo, "rev-parse", "HEAD")
            or "unknown",
            "dirty_paths": dirty_paths,
            "manifest": str(manifest_path.resolve()),
            "repo": str(repo),
        },
        "records": records,
        "release_gate_allowed": False,
        "runner": RUNNER,
        "scalability_claim_allowed": False,
        "schema": RUN_SCHEMA,
        "session_label": session_label,
        "training_claim_allowed": False,
        "validation": validation,
    }


def _expected_cuquantum_configs(
    configuration: Mapping[str, Any],
    allowed: Sequence[CuQuantumConfig],
) -> tuple[CuQuantumConfig, ...]:
    raw_configs = _sequence(
        configuration.get("cuquantum_configs"),
        "configuration.cuquantum_configs",
    )
    allowed_set = set(allowed)
    configs: list[CuQuantumConfig] = []
    for index, value in enumerate(raw_configs):
        entry = _mapping(
            value, f"configuration.cuquantum_configs[{index}]"
        )
        config = CuQuantumConfig(
            str(entry.get("algorithm")),
            _normalize_blocking(entry.get("blocking")),
        )
        if config not in allowed_set:
            raise ValueError(
                f"cuQuantum configuration {config.backend_id!r} is not "
                "part of the frozen scan"
            )
        if entry.get("backend_id") != config.backend_id:
            raise ValueError("cuQuantum backend_id is not reproducible")
        if entry.get("is_strict") is not config.is_strict:
            raise ValueError("cuQuantum is_strict flag is not reproducible")
        configs.append(config)
    if len(set(configs)) != len(configs):
        raise ValueError("cuQuantum configurations must be unique")
    if CuQuantumConfig(*STRICT_CUQUANTUM) not in configs:
        raise ValueError("the strict cuQuantum baseline is required")
    return tuple(configs)


def _validate_backend_result(
    value: object,
    *,
    backend: str,
    repeats: int,
    name: str,
) -> Mapping[str, Any]:
    result = _mapping(value, name)
    samples = _sequence(result.get("samples_seconds"), f"{name}.samples_seconds")
    if len(samples) != repeats:
        raise ValueError(f"{name} must contain exactly {repeats} samples")
    if any(
        not isinstance(sample, (int, float))
        or not math.isfinite(sample)
        or sample <= 0
        for sample in samples
    ):
        raise ValueError(f"{name} samples must be finite positive numbers")
    numeric_samples = [float(sample) for sample in samples]
    median = statistics.median(numeric_samples)
    expected = {
        "cold_seconds": None,
        "max_seconds": max(numeric_samples),
        "median_seconds": median,
        "min_seconds": min(numeric_samples),
        "p90_seconds": _percentile(numeric_samples, 0.9),
    }
    for field, expected_value in expected.items():
        actual = result.get(field)
        if (
            not isinstance(actual, (int, float))
            or not math.isfinite(actual)
            or actual <= 0
        ):
            raise ValueError(f"{name}.{field} must be finite and positive")
        if expected_value is not None and not math.isclose(
            float(actual), expected_value, rel_tol=1e-12, abs_tol=0.0
        ):
            raise ValueError(f"{name}.{field} is not reproducible")
    if result.get("min_seconds") > result.get("median_seconds"):
        raise ValueError(f"{name} median is below its minimum")
    if result.get("median_seconds") > result.get("max_seconds"):
        raise ValueError(f"{name} median is above its maximum")
    if result.get("repeats") != repeats:
        raise ValueError(f"{name}.repeats does not match the manifest")
    _mapping(result.get("metadata"), f"{name}.metadata")
    output_norm = result.get("output_norm")
    if (
        not isinstance(output_norm, (int, float))
        or not math.isfinite(output_norm)
        or output_norm <= 0
    ):
        raise ValueError(f"{name}.output_norm must be finite and positive")
    if backend.startswith("cuquantum:"):
        if not isinstance(result.get("cuquantum_algorithm"), str):
            raise ValueError(f"{name}.cuquantum_algorithm is missing")
        if _normalize_blocking(result.get("cuquantum_blocking")) not in (
            True,
            "auto",
        ):
            raise ValueError(f"{name}.cuquantum_blocking is invalid")
    else:
        metadata = _mapping(result["metadata"], f"{name}.metadata")
        for field in (
            "bond_dims",
            "eager_two_site_regions",
            "max_bond_reached",
            "parameter_count",
            "spatial_two_site_bucket_count",
            "spatial_two_site_bucketed_gate_count",
            "triton_one_site_regions",
            "triton_two_site_regions",
            "truncation_error_count",
        ):
            if field not in metadata:
                raise ValueError(f"{name}.metadata is missing {field!r}")
    return result


def validate_run(
    payload: Mapping[str, Any],
    manifest_path: Path,
) -> None:
    """Fail closed when a raw run does not meet the frozen evidence contract."""

    manifest = validate_manifest(manifest_path)
    (
        manifest_families,
        manifest_constructions,
        shape_matrix,
        manifest_scan,
        validation_qubits,
        validation_depth,
        validation_tolerance,
        warmup,
        repeats,
        _,
    ) = _manifest_lists(manifest)
    expected_top = {
        "schema": RUN_SCHEMA,
        "benchmark": BENCHMARK_ID,
        "runner": RUNNER,
        "execution_semantics": EXECUTION_SEMANTICS,
        "distribution_semantics": EXECUTION_SEMANTICS,
        "evidence_class": "local_non_release",
        "non_release_evidence": True,
        "release_gate_allowed": False,
        "scalability_claim_allowed": False,
        "training_claim_allowed": False,
    }
    for field, expected in expected_top.items():
        if payload.get(field) != expected:
            raise ValueError(
                f"run field {field!r} must equal {expected!r}"
            )
    for field in ("command", "session_label"):
        if not isinstance(payload.get(field), str) or not payload[field]:
            raise ValueError(f"run field {field!r} must be a non-empty string")
    provenance = _mapping(payload.get("provenance"), "provenance")
    if not isinstance(provenance.get("code_revision"), str) or not provenance[
        "code_revision"
    ]:
        raise ValueError("provenance.code_revision must be non-empty")
    dirty = _sequence(provenance.get("dirty_paths"), "provenance.dirty_paths")
    if any(not isinstance(item, str) for item in dirty):
        raise ValueError("provenance.dirty_paths must contain strings")
    if not isinstance(provenance.get("manifest"), str):
        raise ValueError("provenance.manifest must be a string")

    environment = _mapping(payload.get("environment"), "environment")
    for field in (
        "gpu",
        "gpu_uuid",
        "hostname",
        "host_label",
        "device",
    ):
        if field in {"gpu_uuid"} and environment.get(field) is None:
            continue
        if not isinstance(environment.get(field), str) or not environment[field]:
            raise ValueError(f"environment.{field} must be non-empty")
    for field, expected_type in (
        ("cuda_runtime", str),
        ("torch", str),
        ("python", str),
        ("cuquantum", str),
        ("triton", str),
    ):
        if not isinstance(environment.get(field), expected_type):
            raise ValueError(f"environment.{field} is unresolved")

    configuration = _mapping(
        payload.get("configuration"), "configuration"
    )
    if configuration.get("dtype") != "complex64":
        raise ValueError("configuration.dtype must be complex64")
    if configuration.get("batch_size") != 1:
        raise ValueError("configuration.batch_size must be 1")
    if configuration.get("cutoff") != 0.0:
        raise ValueError("configuration.cutoff must be 0.0")
    families = tuple(
        _sequence(configuration.get("families"), "configuration.families")
    )
    constructions = tuple(
        _sequence(
            configuration.get("gate_constructions"),
            "configuration.gate_constructions",
        )
    )
    if not families or any(family not in manifest_families for family in families):
        raise ValueError("configuration.families is invalid")
    if len(set(families)) != len(families):
        raise ValueError("configuration.families must be unique")
    if not constructions or any(
        construction not in manifest_constructions
        for construction in constructions
    ):
        raise ValueError("configuration.gate_constructions is invalid")
    if len(set(constructions)) != len(constructions):
        raise ValueError("configuration.gate_constructions must be unique")
    if (
        tuple(configuration.get("flagquantum_backends", ()))
        != FLAGQUANTUM_BACKENDS
    ):
        raise ValueError("configuration.flagquantum_backends changed")
    cuquantum_configs = _expected_cuquantum_configs(
        configuration, manifest_scan
    )
    observed_shapes = tuple(
        (
            int(
                _mapping(entry, "configuration.shape_matrix[]").get(
                    "n_qubits"
                )
            ),
            int(
                _mapping(entry, "configuration.shape_matrix[]").get(
                    "depth"
                )
            ),
            int(
                _mapping(entry, "configuration.shape_matrix[]").get(
                    "max_bond"
                )
            ),
        )
        for entry in _sequence(
            configuration.get("shape_matrix"),
            "configuration.shape_matrix",
        )
    )
    if observed_shapes != shape_matrix:
        raise ValueError("configuration.shape_matrix changed")
    if configuration.get("manifest_sha256") != _manifest_sha256(
        manifest_path
    ):
        raise ValueError("configuration.manifest_sha256 does not match")

    measurement = _mapping(payload.get("measurement"), "measurement")
    expected_measurement = _mapping(
        manifest["measurement"], "manifest.measurement"
    )
    for field in (
        "clock",
        "synchronization",
        "timed_boundary",
        "cleanup_boundary",
    ):
        if measurement.get(field) != expected_measurement[field]:
            raise ValueError(f"measurement.{field} changed")
    if measurement.get("warmup") != warmup:
        raise ValueError("measurement.warmup does not match the manifest")
    if measurement.get("repeats") != repeats:
        raise ValueError("measurement.repeats does not match the manifest")

    expected_validation_keys = {
        (
            n_qubits,
            construction,
            backend,
        )
        for n_qubits in validation_qubits
        for construction in constructions
        for backend in (
            *FLAGQUANTUM_BACKENDS,
            *(config.backend_id for config in cuquantum_configs),
        )
    }
    validation_records = _sequence(
        payload.get("validation"), "validation"
    )
    observed_validation_keys: list[tuple[int, str, str]] = []
    for index, value in enumerate(validation_records):
        item = _mapping(value, f"validation[{index}]")
        if (
            item.get("family") != "mixed"
            or item.get("depth") != validation_depth
        ):
            raise ValueError(f"validation[{index}] changed family or depth")
        backend = item.get("backend")
        construction = item.get("gate_construction")
        n_qubits = item.get("n_qubits")
        if not isinstance(backend, str) or not isinstance(construction, str):
            raise ValueError(f"validation[{index}] backend is invalid")
        if not isinstance(n_qubits, int):
            raise ValueError(f"validation[{index}] n_qubits is invalid")
        observed_validation_keys.append((n_qubits, construction, backend))
        error = item.get("relative_l2_to_dense")
        if (
            not isinstance(error, (int, float))
            or not math.isfinite(error)
            or error < 0
            or error > validation_tolerance
        ):
            raise ValueError(
                f"validation[{index}] exceeds the relative L2 tolerance"
            )
        dense_norm = item.get("dense_norm")
        if (
            not isinstance(dense_norm, (int, float))
            or not math.isfinite(dense_norm)
            or dense_norm <= 0
        ):
            raise ValueError(f"validation[{index}] dense_norm is invalid")
    if (
        len(observed_validation_keys) != len(expected_validation_keys)
        or set(observed_validation_keys) != expected_validation_keys
    ):
        raise ValueError("validation matrix is incomplete")

    expected_record_keys = [
        (family, construction, n_qubits, depth, max_bond)
        for family in families
        for construction in constructions
        for n_qubits, depth, max_bond in shape_matrix
    ]
    records = _sequence(payload.get("records"), "records")
    if len(records) != len(expected_record_keys):
        raise ValueError("records do not contain the fixed shape matrix")
    backend_ids = [
        *FLAGQUANTUM_BACKENDS,
        *(config.backend_id for config in cuquantum_configs),
    ]
    for index, (record_value, expected_key) in enumerate(
        zip(records, expected_record_keys, strict=True)
    ):
        record = _mapping(record_value, f"records[{index}]")
        key = (
            record.get("family"),
            record.get("gate_construction"),
            record.get("n_qubits"),
            record.get("depth"),
            record.get("max_bond"),
        )
        if key != expected_key:
            raise ValueError(
                f"records[{index}] key {key!r} does not match {expected_key!r}"
            )
        expected_ops = len(
            _build_gate_specs(
                int(record["n_qubits"]),
                int(record["depth"]),
                family=str(record["family"]),
            )
        )
        if record.get("operation_count") != expected_ops:
            raise ValueError(
                f"records[{index}].operation_count is not reproducible"
            )
        backends = _mapping(record.get("backends"), f"records[{index}].backends")
        if set(backends) != set(backend_ids):
            raise ValueError(
                f"records[{index}] backend matrix is incomplete"
            )
        validated = {
            backend: _validate_backend_result(
                backends[backend],
                backend=backend,
                repeats=repeats,
                name=f"records[{index}].backends.{backend}",
            )
            for backend in backend_ids
        }
        strict_median = validated[STRICT_CUQUANTUM_BACKEND][
            "median_seconds"
        ]
        best_backend = min(
            (config.backend_id for config in cuquantum_configs),
            key=lambda backend: validated[backend]["median_seconds"],
        )
        best_median = validated[best_backend]["median_seconds"]
        if record.get("best_cuquantum_backend_id") != best_backend:
            raise ValueError(
                f"records[{index}].best_cuquantum_backend_id is not reproducible"
            )
        if not math.isclose(
            float(record.get("best_cuquantum_median_seconds", math.nan)),
            float(best_median),
            rel_tol=1e-12,
            abs_tol=0.0,
        ):
            raise ValueError(
                f"records[{index}].best_cuquantum_median_seconds is not reproducible"
            )
        for backend, result in validated.items():
            if backend != STRICT_CUQUANTUM_BACKEND:
                relative = result.get("relative_l2_to_strict_cuquantum")
                if (
                    not isinstance(relative, (int, float))
                    or not math.isfinite(relative)
                    or relative < 0
                ):
                    raise ValueError(
                        f"records[{index}].backends.{backend} "
                        "relative_l2_to_strict_cuquantum is invalid"
                    )
            median = result["median_seconds"]
            if not math.isclose(
                float(result.get("speedup_vs_strict_cuquantum", math.nan)),
                float(strict_median / median),
                rel_tol=1e-12,
                abs_tol=0.0,
            ):
                raise ValueError(
                    f"records[{index}].backends.{backend} "
                    "speedup_vs_strict_cuquantum is not reproducible"
                )
            if not math.isclose(
                float(result.get("speedup_vs_best_cuquantum", math.nan)),
                float(best_median / median),
                rel_tol=1e-12,
                abs_tol=0.0,
            ):
                raise ValueError(
                    f"records[{index}].backends.{backend} "
                    "speedup_vs_best_cuquantum is not reproducible"
                )
        triton_ratio = (
            validated["fq-eager"]["median_seconds"]
            / validated["fq-triton"]["median_seconds"]
        )
        if not math.isclose(
            float(
                record.get(
                    "flagquantum_triton_speedup_over_eager", math.nan
                )
            ),
            float(triton_ratio),
            rel_tol=1e-12,
            abs_tol=0.0,
        ):
            raise ValueError(
                f"records[{index}].flagquantum_triton_speedup_over_eager "
                "is not reproducible"
            )


def _relative_range(values: Sequence[float]) -> float:
    center = statistics.median(values)
    if center == 0:
        return 0.0
    return (max(values) - min(values)) / center


def merge_runs(
    payloads: Sequence[Mapping[str, Any]],
    manifest_path: Path,
) -> dict[str, Any]:
    """Merge independent raw sessions into one stability evidence payload."""

    manifest = validate_manifest(manifest_path)
    *_, required_runs = _manifest_lists(manifest)
    if len(payloads) < required_runs:
        raise ValueError(
            f"at least {required_runs} independent runs are required"
        )
    for payload in payloads:
        validate_run(payload, manifest_path)

    ordered = sorted(
        payloads, key=lambda item: (str(item["session_label"]), item["command"])
    )
    labels = [payload["session_label"] for payload in ordered]
    if len(set(labels)) != len(labels):
        raise ValueError("session_label values must be unique")

    fixed_paths = (
        ("provenance", "code_revision"),
        ("environment", "gpu"),
        ("environment", "gpu_uuid"),
        ("environment", "hostname"),
        ("environment", "host_label"),
    )
    for section, field in fixed_paths:
        values = {
            _mapping(payload[section], section).get(field)
            for payload in ordered
        }
        if len(values) != 1:
            raise ValueError(
                f"all runs must share the same {section}.{field}"
            )

    configuration_keys = (
        "batch_size",
        "cutoff",
        "cuquantum_configs",
        "dtype",
        "families",
        "flagquantum_backends",
        "gate_constructions",
        "manifest_sha256",
        "shape_matrix",
    )
    for key in configuration_keys:
        values = {
            json.dumps(
                _mapping(payload["configuration"], "configuration").get(key),
                sort_keys=True,
            )
            for payload in ordered
        }
        if len(values) != 1:
            raise ValueError(
                f"all runs must share the same configuration.{key}"
            )

    first = ordered[0]
    configuration = _mapping(
        first["configuration"], "configuration"
    )
    backend_ids = [
        *FLAGQUANTUM_BACKENDS,
        *(
            str(entry["backend_id"])
            for entry in _sequence(
                configuration["cuquantum_configs"],
                "configuration.cuquantum_configs",
            )
        ),
    ]
    cuquantum_backend_ids = [
        str(entry["backend_id"])
        for entry in _sequence(
            configuration["cuquantum_configs"],
            "configuration.cuquantum_configs",
        )
    ]

    aggregated_records: list[dict[str, Any]] = []
    for record_index, record_value in enumerate(
        _sequence(first["records"], "records")
    ):
        base_record = _mapping(
            record_value, f"records[{record_index}]"
        )
        round_records = [
            _sequence(payload["records"], "records")[record_index]
            for payload in ordered
        ]
        backend_aggregates: dict[str, dict[str, Any]] = {}
        round_medians_by_backend: dict[str, list[float]] = {}
        for backend in backend_ids:
            medians = [
                float(
                    _mapping(
                        _mapping(round_record, "record")["backends"],
                        "record.backends",
                    )[backend]["median_seconds"]
                )
                for round_record in round_records
            ]
            round_medians_by_backend[backend] = medians
            backend_aggregates[backend] = {
                "cross_run_relative_range": _relative_range(medians),
                "median_seconds": statistics.median(medians),
                "round_max_seconds": max(medians),
                "round_medians_seconds": medians,
                "round_min_seconds": min(medians),
            }

        strict_round_medians = round_medians_by_backend[
            STRICT_CUQUANTUM_BACKEND
        ]
        best_backend = min(
            cuquantum_backend_ids,
            key=lambda backend: backend_aggregates[backend][
                "median_seconds"
            ],
        )
        best_median = backend_aggregates[best_backend]["median_seconds"]
        strict_median = backend_aggregates[STRICT_CUQUANTUM_BACKEND][
            "median_seconds"
        ]
        best_round_medians = round_medians_by_backend[best_backend]
        for backend in backend_ids:
            aggregate = backend_aggregates[backend]
            median = aggregate["median_seconds"]
            round_speedups_vs_strict = [
                strict_median_round / backend_median_round
                for strict_median_round, backend_median_round in zip(
                    strict_round_medians,
                    round_medians_by_backend[backend],
                    strict=True,
                )
            ]
            aggregate["speedup_vs_strict_cuquantum"] = (
                strict_median / median
            )
            aggregate["speedup_vs_strict_cuquantum_rounds"] = (
                round_speedups_vs_strict
            )
            aggregate["speedup_vs_best_cuquantum"] = best_median / median
            aggregate["speedup_vs_best_cuquantum_rounds"] = [
                best_round_median / backend_round_median
                for best_round_median, backend_round_median in zip(
                    best_round_medians,
                    round_medians_by_backend[backend],
                    strict=True,
                )
            ]

        aggregated_records.append(
            {
                "backends": backend_aggregates,
                "best_cuquantum_backend_id": best_backend,
                "best_cuquantum_median_seconds": best_median,
                "depth": int(base_record["depth"]),
                "family": str(base_record["family"]),
                "gate_construction": str(
                    base_record["gate_construction"]
                ),
                "max_bond": int(base_record["max_bond"]),
                "n_qubits": int(base_record["n_qubits"]),
                "operation_count": int(base_record["operation_count"]),
                "rounds": len(ordered),
            }
        )

    summary_backends: list[dict[str, Any]] = []
    for family in configuration["families"]:
        for construction in configuration["gate_constructions"]:
            subset = [
                record
                for record in aggregated_records
                if record["family"] == family
                and record["gate_construction"] == construction
            ]
            for backend in backend_ids:
                strict_speedups = [
                    record["backends"][backend][
                        "speedup_vs_strict_cuquantum"
                    ]
                    for record in subset
                ]
                best_speedups = [
                    record["backends"][backend][
                        "speedup_vs_best_cuquantum"
                    ]
                    for record in subset
                ]
                relative_ranges = [
                    record["backends"][backend][
                        "cross_run_relative_range"
                    ]
                    for record in subset
                ]
                summary_backends.append(
                    {
                        "backend": backend,
                        "cases": len(subset),
                        "cases_below_one_vs_best_cuquantum": sum(
                            value < 1.0 for value in best_speedups
                        ),
                        "cases_below_one_vs_strict_cuquantum": sum(
                            value < 1.0 for value in strict_speedups
                        ),
                        "family": family,
                        "gate_construction": construction,
                        "max_cross_run_relative_range": max(
                            relative_ranges
                        ),
                        "max_speedup_vs_best_cuquantum": max(best_speedups),
                        "max_speedup_vs_strict_cuquantum": max(
                            strict_speedups
                        ),
                        "median_speedup_vs_best_cuquantum": (
                            statistics.median(best_speedups)
                        ),
                        "median_speedup_vs_strict_cuquantum": (
                            statistics.median(strict_speedups)
                        ),
                        "min_speedup_vs_best_cuquantum": min(best_speedups),
                        "min_speedup_vs_strict_cuquantum": min(
                            strict_speedups
                        ),
                    }
                )

    triton_rows: list[dict[str, Any]] = []
    for family in configuration["families"]:
        for construction in configuration["gate_constructions"]:
            subset = [
                record
                for record in aggregated_records
                if record["family"] == family
                and record["gate_construction"] == construction
            ]
            ratios = [
                record["backends"]["fq-eager"]["median_seconds"]
                / record["backends"]["fq-triton"]["median_seconds"]
                for record in subset
            ]
            triton_rows.append(
                {
                    "cases": len(subset),
                    "family": family,
                    "gate_construction": construction,
                    "max_triton_speedup_over_eager": max(ratios),
                    "median_triton_speedup_over_eager": (
                        statistics.median(ratios)
                    ),
                    "min_triton_speedup_over_eager": min(ratios),
                }
            )

    cuquantum_rows: list[dict[str, Any]] = []
    for backend in cuquantum_backend_ids:
        speedups = [
            record["backends"][backend]["speedup_vs_strict_cuquantum"]
            for record in aggregated_records
        ]
        wins = sum(
            record["best_cuquantum_backend_id"] == backend
            for record in aggregated_records
        )
        cuquantum_rows.append(
            {
                "backend_id": backend,
                "cases": len(aggregated_records),
                "cases_fastest": wins,
                "max_speedup_vs_strict_cuquantum": max(speedups),
                "median_speedup_vs_strict_cuquantum": (
                    statistics.median(speedups)
                ),
                "min_speedup_vs_strict_cuquantum": min(speedups),
            }
        )

    return {
        "benchmark": BENCHMARK_ID,
        "configuration": configuration,
        "distribution_semantics": EXECUTION_SEMANTICS,
        "evidence_class": "local_non_release",
        "evidence_schema": EVIDENCE_SCHEMA,
        "execution_semantics": EXECUTION_SEMANTICS,
        "non_release_evidence": True,
        "release_gate_allowed": False,
        "runner": RUNNER,
        "runs": ordered,
        "scalability_blockers": [
            "single-device pure-forward timing is not distributed "
            "scalability evidence",
            "single-device pure-forward timing is not training-step evidence",
        ],
        "scalability_claim_allowed": False,
        "schema": EVIDENCE_SCHEMA,
        "session_labels": labels,
        "summary": {
            "by_backend": summary_backends,
            "cuquantum_selection": cuquantum_rows,
            "max_cross_run_relative_range": max(
                item["cross_run_relative_range"]
                for record in aggregated_records
                for item in record["backends"].values()
            ),
            "triton_vs_eager": triton_rows,
        },
        "training_claim_allowed": False,
    }


def validate_evidence(
    payload: Mapping[str, Any],
    manifest_path: Path,
) -> None:
    """Validate a merged artifact and verify its canonical reconstruction."""

    expected = {
        "schema": EVIDENCE_SCHEMA,
        "evidence_schema": EVIDENCE_SCHEMA,
        "benchmark": BENCHMARK_ID,
        "runner": RUNNER,
        "execution_semantics": EXECUTION_SEMANTICS,
        "distribution_semantics": EXECUTION_SEMANTICS,
        "evidence_class": "local_non_release",
        "non_release_evidence": True,
        "release_gate_allowed": False,
        "scalability_claim_allowed": False,
        "training_claim_allowed": False,
    }
    for field, value in expected.items():
        if payload.get(field) != value:
            raise ValueError(
                f"evidence field {field!r} must equal {value!r}"
            )
    runs = _sequence(payload.get("runs"), "runs")
    rebuilt = merge_runs(
        [_mapping(run, f"runs[{index}]") for index, run in enumerate(runs)],
        manifest_path,
    )
    if dict(payload) != rebuilt:
        raise ValueError(
            "evidence payload is not the canonical merge of its raw runs"
        )


def _read_payload(path: Path) -> Mapping[str, Any]:
    return _load_json(path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="frozen benchmark manifest",
    )
    subparsers = parser.add_subparsers(dest="action", required=True)

    run = subparsers.add_parser("run", help="collect one raw benchmark session")
    run.add_argument(
        "--family",
        choices=("mixed", "tfim", "all"),
        default="mixed",
    )
    run.add_argument(
        "--gate-construction",
        choices=("public", "prebuilt", "both"),
        default="both",
    )
    run.add_argument(
        "--cuquantum-config",
        default="baseline",
        help=(
            "baseline, all, or comma-separated algorithm:true|auto entries; "
            "the strict gesvd/blocking=true baseline is always included"
        ),
    )
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--host-label", default=socket.gethostname())
    run.add_argument("--session-label")
    run.add_argument("--source-revision")
    run.add_argument("--repo", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument(
        "--progress",
        action="store_true",
        help="log each benchmark record to stderr",
    )

    merge = subparsers.add_parser("merge", help="merge independent raw runs")
    merge.add_argument("--input", type=Path, action="append", required=True)
    merge.add_argument("--output", type=Path, required=True)

    validate = subparsers.add_parser(
        "validate", help="validate one raw run or merged evidence"
    )
    validate.add_argument("--input", type=Path, required=True)
    return parser


def _write_diagnostic(
    path: Path,
    *,
    action: str,
    error: Exception,
    manifest_path: Path,
) -> None:
    payload = {
        "action": action,
        "error": str(error),
        "error_type": type(error).__name__,
        "manifest": str(manifest_path.resolve()),
        "schema": DIAGNOSTIC_SCHEMA,
        "status": "failed",
    }
    _write_json(path, payload)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest_path = args.manifest.resolve()
    try:
        manifest = validate_manifest(manifest_path)
        if args.action == "run":
            if args.repo is None:
                args.repo = Path(__file__).resolve().parents[1]
            payload = collect_run(args, manifest, manifest_path)
            validate_run(payload, manifest_path)
            _write_json(args.output, payload)
            printed = {
                "output": str(args.output),
                "schema": payload["schema"],
                "session_label": payload["session_label"],
                "validated": True,
            }
        elif args.action == "merge":
            payload = merge_runs(
                [_read_payload(path) for path in args.input],
                manifest_path,
            )
            validate_evidence(payload, manifest_path)
            _write_json(args.output, payload)
            printed = {
                "output": str(args.output),
                "schema": payload["schema"],
                "sessions": payload["session_labels"],
                "validated": True,
            }
        else:
            payload = _read_payload(args.input)
            if payload.get("schema") == RUN_SCHEMA:
                validate_run(payload, manifest_path)
                kind = "run"
            elif payload.get("schema") == EVIDENCE_SCHEMA:
                validate_evidence(payload, manifest_path)
                kind = "evidence"
            else:
                raise ValueError("input is neither a raw run nor evidence")
            printed = {
                "input": str(args.input),
                "kind": kind,
                "validated": True,
            }
    except Exception as error:
        if args.action == "run" and args.output is not None:
            _write_diagnostic(
                args.output,
                action=args.action,
                error=error,
                manifest_path=manifest_path,
            )
        raise
    print(json.dumps(printed, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
