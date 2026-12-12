"""Collect two-host, two-compiler dispatch evidence for GR-004."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import socket
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from flagquantum.simulation.kernels.provenance import triton_compiler_provenance

RUN_SCHEMA = "flagquantum.kernel_benchmark_run.statevector_rx_rz_tangent_dispatch.v1"
EVIDENCE_SCHEMA = "flagquantum.kernel_benchmark.statevector_rx_rz_tangent_dispatch.v1"
SEMANTIC_ID = "gradient.jacobian.rx_rz_sequence"
IMPLEMENTATION_ID = "FQKI-TRITON-GR-004-A"
RUNNER = "benchmarks/statevector_rx_rz_tangent_dispatch.py"
COMPILER_LANES = ("stock_triton", "flagtree")
SHAPE_MATRIX = (
    (1, 1 << 9, 1, True),
    (1, 1 << 9, 4, True),
    (1, 1 << 12, 16, True),
    (1, 1 << 16, 16, True),
    (1, 1 << 12, 64, True),
    (8, 1 << 12, 16, True),
)
RESULT_NAMES = ("catalog_dispatch", "pytorch_eager", "torch_compile")
PERFORMANCE_FLOOR = 1.0
TANGENT_ATOL = 2e-5
TANGENT_RTOL = 2e-5
_FULL_REVISION = re.compile(r"^[0-9a-f]{40}$")


def _measure(
    function: Callable[[], object],
    *,
    warmup: int,
    repeats: int,
    group_size: int,
) -> dict[str, object]:
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(group_size):
            function()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - started) / group_size)
    return {
        "samples_seconds_per_invocation": samples,
        "median_seconds_per_invocation": statistics.median(samples),
    }


def _pytorch_reference(
    state: torch.Tensor,
    rx_angles: torch.Tensor,
    rz_angles: torch.Tensor,
) -> torch.Tensor:
    """Propagate every parameter tangent with ordinary PyTorch operations."""

    batch = int(state.shape[0])
    depth = int(rx_angles.shape[1])
    parameter = torch.arange(2 * depth, device=state.device).reshape(-1, 1, 1, 1)
    output = state
    tangents = torch.zeros(
        2 * depth, *state.shape, dtype=state.dtype, device=state.device
    )
    for layer in range(depth):
        half_rx = 0.5 * rx_angles[:, layer].reshape(batch, 1)
        sin_rx, cos_rx = torch.sin(half_rx), torch.cos(half_rx)
        zero, one = output[..., 0], output[..., 1]
        rx_output = torch.stack(
            (
                cos_rx * zero - 1j * sin_rx * one,
                -1j * sin_rx * zero + cos_rx * one,
            ),
            dim=-1,
        )
        tangent_zero, tangent_one = tangents[..., 0], tangents[..., 1]
        tangent_cos_rx = cos_rx.unsqueeze(0)
        tangent_sin_rx = sin_rx.unsqueeze(0)
        tangents = torch.stack(
            (
                tangent_cos_rx * tangent_zero - 1j * tangent_sin_rx * tangent_one,
                -1j * tangent_sin_rx * tangent_zero + tangent_cos_rx * tangent_one,
            ),
            dim=-1,
        )
        rx_derivative = torch.stack(
            (
                -0.5 * sin_rx * zero - 0.5j * cos_rx * one,
                -0.5j * cos_rx * zero - 0.5 * sin_rx * one,
            ),
            dim=-1,
        )
        tangents = tangents + (parameter == 2 * layer) * rx_derivative.unsqueeze(0)

        half_rz = 0.5 * rz_angles[:, layer].reshape(batch, 1)
        phase = torch.stack((torch.exp(-1j * half_rz), torch.exp(1j * half_rz)), dim=-1)
        tangents = tangents * phase.unsqueeze(0)
        rz_derivative = rx_output * torch.stack(
            (-0.5j * phase[..., 0], 0.5j * phase[..., 1]), dim=-1
        )
        tangents = tangents + (parameter == 2 * layer + 1) * rz_derivative.unsqueeze(0)
        output = rx_output * phase
    return tangents


def _median(result: Mapping[str, object]) -> float:
    value = result.get("median_seconds_per_invocation")
    if not isinstance(value, (int, float)):
        raise TypeError("benchmark median must be numeric")
    return float(value)


def _case(
    batch: int,
    pairs: int,
    depth: int,
    default_eligible: bool,
    *,
    seed: int,
    warmup: int,
    repeats: int,
    group_size: int,
) -> dict[str, object]:
    from flagquantum.simulation.kernels.triton.statevector.single_qubit_loop import (
        repeated_rx_rz_tangents,
    )

    generator = torch.Generator(device="cuda").manual_seed(seed)
    state = torch.randn(
        batch,
        pairs,
        2,
        device="cuda",
        dtype=torch.complex64,
        generator=generator,
    )
    rx_angles = torch.randn(
        batch,
        depth,
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    rz_angles = torch.randn(
        batch,
        depth,
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    compiled_reference = torch.compile(
        _pytorch_reference, fullgraph=True, dynamic=False
    )

    def catalog_dispatch() -> torch.Tensor:
        return repeated_rx_rz_tangents(state, rx_angles, rz_angles)

    def pytorch_eager() -> torch.Tensor:
        return _pytorch_reference(state, rx_angles, rz_angles)

    def compiled_pytorch() -> torch.Tensor:
        return compiled_reference(state, rx_angles, rz_angles)

    actual_tangents = catalog_dispatch()
    expected_tangents = pytorch_eager()
    compiled_tangents = compiled_pytorch()
    torch.testing.assert_close(
        actual_tangents,
        expected_tangents,
        atol=TANGENT_ATOL,
        rtol=TANGENT_RTOL,
    )
    torch.testing.assert_close(
        compiled_tangents,
        expected_tangents,
        atol=TANGENT_ATOL,
        rtol=TANGENT_RTOL,
    )
    tangent_difference = actual_tangents - expected_tangents
    results = {
        "catalog_dispatch": _measure(
            catalog_dispatch,
            warmup=warmup,
            repeats=repeats,
            group_size=group_size,
        ),
        "pytorch_eager": _measure(
            pytorch_eager,
            warmup=warmup,
            repeats=repeats,
            group_size=group_size,
        ),
        "torch_compile": _measure(
            compiled_pytorch,
            warmup=warmup,
            repeats=repeats,
            group_size=group_size,
        ),
    }
    catalog_median = _median(results["catalog_dispatch"])
    return {
        "shape": {
            "batch": batch,
            "pairs": pairs,
            "depth": depth,
        },
        "dtype": "complex64",
        "layout": "parameter_major_tangents",
        "default_eligible": default_eligible,
        "tangent_reference_maximum_absolute_value": float(
            torch.max(torch.abs(expected_tangents))
        ),
        "tangent_maximum_absolute_error": float(
            torch.max(torch.abs(tangent_difference))
        ),
        "tangent_relative_l2_error": float(
            torch.linalg.vector_norm(tangent_difference)
            / torch.linalg.vector_norm(expected_tangents).clamp_min(
                torch.finfo(torch.float32).eps
            )
        ),
        **results,
        "speedup_over_pytorch_eager": _median(results["pytorch_eager"])
        / catalog_median,
        "speedup_over_torch_compile": _median(results["torch_compile"])
        / catalog_median,
    }


def collect_run(args: argparse.Namespace) -> dict[str, object]:
    """Execute one fixed compiler lane and return its raw measurements."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GR-004 benchmark evidence")
    distribution, version, integration_path, identity_status = (
        triton_compiler_provenance()
    )
    expected = {
        "stock_triton": ("triton", "direct"),
        "flagtree": ("flagtree", "flagtree"),
    }[args.compiler_lane]
    if (
        identity_status != "resolved"
        or distribution != expected[0]
        or integration_path != expected[1]
    ):
        raise RuntimeError(
            f"{args.compiler_lane} requires compiler identity {expected!r}; "
            f"found {(distribution, integration_path)!r}"
        )
    import triton

    properties = torch.cuda.get_device_properties(0)
    cases = [
        _case(
            batch,
            pairs,
            depth,
            default_eligible,
            seed=args.seed + index,
            warmup=args.warmup,
            repeats=args.repeats,
            group_size=args.group_size,
        )
        for index, (
            batch,
            pairs,
            depth,
            default_eligible,
        ) in enumerate(SHAPE_MATRIX)
    ]
    return {
        "schema": RUN_SCHEMA,
        "semantic_id": SEMANTIC_ID,
        "implementation_id": IMPLEMENTATION_ID,
        "source_revision": args.source_revision,
        "runner": RUNNER,
        "command": shlex.join(sys.argv),
        "host_label": args.host_label,
        "reported_hostname": socket.gethostname(),
        "compiler_lane": args.compiler_lane,
        "execution_semantics": "single_device_fast_path",
        "release_gate_allowed": False,
        "scalability_claim_allowed": False,
        "compiler": {
            "distribution": distribution,
            "version": version,
            "triton_api_version": triton.__version__,
            "integration_path": integration_path,
            "backend": triton.runtime.driver.active.get_current_target().backend,
            "identity_source": "python_package_metadata",
            "identity_status": identity_status,
        },
        "environment": {
            "gpu": properties.name,
            "gpu_total_memory_bytes": properties.total_memory,
            "cuda_runtime": torch.version.cuda,
            "pytorch": torch.__version__,
            "python": sys.version.split()[0],
        },
        "measurement": {
            "clock": "time.perf_counter",
            "synchronization": "torch.cuda.synchronize after each invocation group",
            "warmup": args.warmup,
            "repeats": args.repeats,
            "group_size": args.group_size,
            "seed": args.seed,
        },
        "cases": cases,
    }


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _sequence(value: object, name: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def validate_run(payload: Mapping[str, Any]) -> None:
    """Fail closed when one raw run violates the fixed evidence contract."""

    for field, value in {
        "schema": RUN_SCHEMA,
        "semantic_id": SEMANTIC_ID,
        "implementation_id": IMPLEMENTATION_ID,
        "runner": RUNNER,
        "execution_semantics": "single_device_fast_path",
        "release_gate_allowed": False,
        "scalability_claim_allowed": False,
    }.items():
        if payload.get(field) != value:
            raise ValueError(f"run field {field!r} must equal {value!r}")
    revision = payload.get("source_revision")
    if not isinstance(revision, str) or _FULL_REVISION.fullmatch(revision) is None:
        raise ValueError("source_revision must be a full lowercase Git revision")
    lane = payload.get("compiler_lane")
    if lane not in COMPILER_LANES:
        raise ValueError("compiler_lane is not recognized")
    compiler = _mapping(payload.get("compiler"), "compiler")
    expected = {
        "stock_triton": ("triton", "direct"),
        "flagtree": ("flagtree", "flagtree"),
    }[lane]
    if (
        compiler.get("distribution") != expected[0]
        or compiler.get("integration_path") != expected[1]
        or compiler.get("backend") != "cuda"
        or compiler.get("identity_status") != "resolved"
    ):
        raise ValueError("run compiler identity does not match its lane")
    measurement = _mapping(payload.get("measurement"), "measurement")
    repeats = measurement.get("repeats")
    if not isinstance(repeats, int) or repeats <= 0:
        raise ValueError("measurement repeats must be positive")
    observed = []
    for index, case_value in enumerate(_sequence(payload.get("cases"), "cases")):
        case = _mapping(case_value, f"cases[{index}]")
        shape = _mapping(case.get("shape"), f"cases[{index}].shape")
        observed.append(
            (
                shape.get("batch"),
                shape.get("pairs"),
                shape.get("depth"),
                case.get("default_eligible"),
            )
        )
        tangent_reference = case.get("tangent_reference_maximum_absolute_value")
        tangent_error = case.get("tangent_maximum_absolute_error")
        if not all(
            isinstance(value, (int, float))
            for value in (tangent_reference, tangent_error)
        ):
            raise ValueError(f"cases[{index}] correctness values must be numeric")
        tangent_limit = TANGENT_ATOL + TANGENT_RTOL * float(tangent_reference)
        if float(tangent_error) > tangent_limit:
            raise ValueError(f"cases[{index}] exceeds the tangent tolerance")
        medians = {}
        for result_name in RESULT_NAMES:
            result = _mapping(case.get(result_name), f"cases[{index}].{result_name}")
            samples = _sequence(
                result.get("samples_seconds_per_invocation"),
                f"cases[{index}].{result_name}.samples_seconds_per_invocation",
            )
            if len(samples) != repeats or any(
                not isinstance(sample, (int, float)) or sample <= 0
                for sample in samples
            ):
                raise ValueError(f"cases[{index}].{result_name} samples are invalid")
            median = statistics.median(samples)
            if result.get("median_seconds_per_invocation") != median:
                raise ValueError(f"cases[{index}].{result_name} median is invalid")
            medians[result_name] = median
        speedups = {
            "speedup_over_pytorch_eager": medians["pytorch_eager"]
            / medians["catalog_dispatch"],
            "speedup_over_torch_compile": medians["torch_compile"]
            / medians["catalog_dispatch"],
        }
        for name, speedup in speedups.items():
            if case.get(name) != speedup:
                raise ValueError(f"cases[{index}] {name} is not reproducible")
            if case.get("default_eligible") and speedup < PERFORMANCE_FLOOR:
                raise ValueError(f"cases[{index}] misses the {name} performance floor")
    if tuple(observed) != SHAPE_MATRIX:
        raise ValueError("run does not contain the fixed GR-004 shape matrix")


def merge_runs(
    payloads: Sequence[Mapping[str, Any]], *, required_hosts: Sequence[str]
) -> dict[str, object]:
    """Combine the required host and compiler matrix into one artifact."""

    if not required_hosts or len(set(required_hosts)) != len(required_hosts):
        raise ValueError("required hosts must be unique and non-empty")
    for payload in payloads:
        validate_run(payload)
    revisions = {payload["source_revision"] for payload in payloads}
    if len(revisions) != 1:
        raise ValueError("all runs must record one source revision")
    observed = {(run["host_label"], run["compiler_lane"]) for run in payloads}
    expected = {(host, lane) for host in required_hosts for lane in COMPILER_LANES}
    if observed != expected or len(payloads) != len(expected):
        raise ValueError("runs must contain every host/compiler lane exactly once")
    ordered = sorted(
        payloads, key=lambda item: (item["host_label"], item["compiler_lane"])
    )
    eager_speedups = [
        float(case["speedup_over_pytorch_eager"])
        for run in ordered
        for case in run["cases"]
        if case["default_eligible"]
    ]
    compiled_speedups = [
        float(case["speedup_over_torch_compile"])
        for run in ordered
        for case in run["cases"]
        if case["default_eligible"]
    ]
    return {
        "benchmark": "statevector_rx_rz_tangent_dispatch",
        "schema": EVIDENCE_SCHEMA,
        "semantic_id": SEMANTIC_ID,
        "implementation_id": IMPLEMENTATION_ID,
        "source_revision": next(iter(revisions)),
        "runner": RUNNER,
        "execution_semantics": "single_device_fast_path",
        "distribution_semantics": "single_device_fast_path",
        "evidence_scope": "development_hardware_evidence",
        "claim_evidence_type": "development_smoke",
        "benchmark_evidence_class": "local_non_release",
        "non_release_evidence": True,
        "release_gate_allowed": False,
        "scalability_claim_allowed": False,
        "scalability_blockers": [
            "single-device kernel evidence is not distributed scalability evidence"
        ],
        "required_hosts": sorted(required_hosts),
        "required_compiler_lanes": list(COMPILER_LANES),
        "performance_floor": PERFORMANCE_FLOOR,
        "minimum_default_window_speedup_over_pytorch_eager": min(eager_speedups),
        "minimum_default_window_speedup_over_torch_compile": min(compiled_speedups),
        "default_window_passed": all(
            speedup >= PERFORMANCE_FLOOR
            for speedup in (*eager_speedups, *compiled_speedups)
        ),
        "dispatch_decision": "eligible_for_default",
        "runs": ordered,
    }


def validate_evidence(payload: Mapping[str, Any]) -> None:
    """Validate a checked-in aggregate without importing an accelerator provider."""

    for field, value in {
        "benchmark": "statevector_rx_rz_tangent_dispatch",
        "schema": EVIDENCE_SCHEMA,
        "semantic_id": SEMANTIC_ID,
        "implementation_id": IMPLEMENTATION_ID,
        "runner": RUNNER,
        "execution_semantics": "single_device_fast_path",
        "distribution_semantics": "single_device_fast_path",
        "non_release_evidence": True,
        "release_gate_allowed": False,
        "scalability_claim_allowed": False,
        "required_compiler_lanes": list(COMPILER_LANES),
        "performance_floor": PERFORMANCE_FLOOR,
        "dispatch_decision": "eligible_for_default",
    }.items():
        if payload.get(field) != value:
            raise ValueError(f"evidence field {field!r} must equal {value!r}")
    required_hosts = _sequence(payload.get("required_hosts"), "required_hosts")
    runs = _sequence(payload.get("runs"), "runs")
    rebuilt = merge_runs(runs, required_hosts=required_hosts)
    for field in (
        "source_revision",
        "minimum_default_window_speedup_over_pytorch_eager",
        "minimum_default_window_speedup_over_torch_compile",
        "default_window_passed",
    ):
        if payload.get(field) != rebuilt[field]:
            raise ValueError(f"evidence field {field!r} is not reproducible")
    if not payload.get("scalability_blockers"):
        raise ValueError("local evidence must name its scalability blocker")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--host-label", required=True)
    run.add_argument("--compiler-lane", choices=COMPILER_LANES, required=True)
    run.add_argument("--source-revision", required=True)
    run.add_argument("--warmup", type=int, default=10)
    run.add_argument("--repeats", type=int, default=30)
    run.add_argument("--group-size", type=int, default=3)
    run.add_argument("--seed", type=int, default=261009)
    run.add_argument("--output", type=Path, required=True)
    merge = subparsers.add_parser("merge")
    merge.add_argument("--input", type=Path, action="append", required=True)
    merge.add_argument("--required-host", action="append", required=True)
    merge.add_argument("--output", type=Path, required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--input", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run":
        payload = collect_run(args)
        validate_run(payload)
        _write_json(args.output, payload)
    elif args.command == "merge":
        payloads = [json.loads(path.read_text(encoding="utf-8")) for path in args.input]
        payload = merge_runs(payloads, required_hosts=args.required_host)
        validate_evidence(payload)
        _write_json(args.output, payload)
    else:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        validate_evidence(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
