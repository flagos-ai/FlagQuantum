"""Exact forward comparison of FlagQuantum MPS and cuQuantum NetworkState MPS.

The suite is loaded from ``mps_cuquantum_forward_v1.json``. Every circuit fits
the configured cap exactly. A CPU complex128 dense evolution supplies the
independent reference. Only forward execution is timed. No gradients,
measurements, sampling, circuit construction, gate creation, reference checks,
or output materialization enter the timing samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import statistics
import struct
import sys
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import flagquantum as fq  # noqa: E402
from flagquantum.simulation.mps import run_mps  # noqa: E402

SCHEMA_VERSION = "flagquantum.mps_cuquantum_forward.report.v1"
MANIFEST_SCHEMA = "flagquantum.mps_cuquantum_forward.suite.v1"
DEFAULT_MANIFEST = (
    Path(__file__).resolve().parent / "manifests" / "mps_cuquantum_forward_v1.json"
)
FIDELITY_TOL = 1e-5
NORM_TOL = 1e-4
# The engines consume the same complex64 gate matrices that the complex128
# reference evolves. Rounding those unitaries to complex64 can accumulate a
# few parts per million in the reference norm, long before any engine error.
REFERENCE_NORM_TOL = 1e-5
REGRESSION_FRACTION = 0.05
TARGET_SPEEDUP = 1.5
MIN_CERTIFIED_ITERATIONS = 31
DRIVERS = ("gesvd", "gesvdj", "gesvdp")
FAMILIES = frozenset({"random", "brickwork", "qaoa", "tfim", "qft", "swap"})
TUNED_FLAGS = {
    "FQ_MPS_AUTO": "1",
    "FQ_MPS_SVD_STATS": "1",
    "FQ_TRITON_MPS_GATE_QR": "1",
    "FQ_TRITON_MPS_QR": "1",
    "FQ_TRITON_MPS_TWO_SITE": "1",
}
FULL_REVISION = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class Case:
    family: str
    wires: int
    depth: int
    cap: int
    seed: int

    @property
    def name(self) -> str:
        return f"{self.family}-{self.wires}-{self.depth}-{self.cap}-{self.seed}"


@dataclass(frozen=True)
class Gate:
    wires: tuple[int, ...]
    matrix: torch.Tensor
    native: str | None = None


@dataclass(frozen=True)
class Suite:
    cases: tuple[Case, ...]
    drivers: tuple[str, ...]
    warmup: int
    iterations: int
    manifest_sha256: str


def _require_number(value: Any, *, owner: str, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"{owner} must be a finite number")
    if positive and float(value) <= 0:
        raise ValueError(f"{owner} must be positive")
    return float(value)


def load_suite(path: Path = DEFAULT_MANIFEST) -> Suite:
    """Load and validate the public fixed suite without loosening thresholds."""
    raw = path.read_bytes()
    payload = json.loads(raw)
    if payload.get("schema_version") != MANIFEST_SCHEMA:
        raise ValueError("Unexpected MPS cuQuantum benchmark manifest schema")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Benchmark manifest requires a nonempty case list")
    cases: list[Case] = []
    names: set[str] = set()
    for item in raw_cases:
        if not isinstance(item, dict) or set(item) != {
            "family",
            "wires",
            "depth",
            "cap",
            "seed",
        }:
            raise ValueError("Every benchmark case must contain fixed fields")
        family = item["family"]
        wires = item["wires"]
        depth = item["depth"]
        cap = item["cap"]
        seed = item["seed"]
        if family not in FAMILIES:
            raise ValueError(f"Unknown circuit family {family!r}")
        if type(wires) is not int or not 8 <= wires <= 12:
            raise ValueError("Certified dense-reference cases require 8 to 12 wires")
        if type(depth) is not int or depth < 1:
            raise ValueError("Benchmark depth must be a positive integer")
        if type(cap) is not int or cap != 1 << (wires // 2):
            raise ValueError("Certified cases require the full-rank bond cap")
        if type(seed) is not int:
            raise ValueError("Benchmark seed must be an integer")
        case = Case(family, wires, depth, cap, seed)
        if case.name in names:
            raise ValueError(f"Duplicate benchmark case {case.name}")
        names.add(case.name)
        cases.append(case)
    drivers = tuple(payload.get("drivers", ()))
    if drivers != DRIVERS:
        raise ValueError("Benchmark drivers must remain GESVD, GESVDJ and GESVDP")
    tolerances = payload.get("tolerances", {})
    if (
        tolerances.get("fidelity_error") != FIDELITY_TOL
        or tolerances.get("norm_squared_error") != NORM_TOL
    ):
        raise ValueError("Benchmark tolerances differ from the certified thresholds")
    timing = payload.get("timing", {})
    warmup = timing.get("warmup")
    iterations = timing.get("iterations")
    if (
        type(warmup) is not int
        or type(iterations) is not int
        or warmup < 1
        or iterations < MIN_CERTIFIED_ITERATIONS
        or timing.get("order") != "cyclic_rotation"
        or timing.get("statistic") != "median"
    ):
        raise ValueError("Benchmark timing protocol is incomplete or too short")
    targets = payload.get("targets", {})
    if (
        targets.get("single_node_cuquantum_geomean_speedup") != TARGET_SPEEDUP
        or targets.get("certified_regression_fraction") != REGRESSION_FRACTION
    ):
        raise ValueError("Benchmark targets differ from the certified targets")
    return Suite(
        tuple(cases),
        drivers,
        warmup,
        iterations,
        hashlib.sha256(raw).hexdigest(),
    )


def _native(matrix: torch.Tensor, name: str) -> torch.Tensor:
    return matrix.to(torch.complex64).contiguous()


def _fixed_gates() -> dict[str, torch.Tensor]:
    eye = torch.eye(2, dtype=torch.complex64)
    x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64)
    h = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64) / math.sqrt(2)
    cx = torch.block_diag(eye, x)
    cz = torch.diag(torch.tensor([1, 1, 1, -1], dtype=torch.complex64))
    swap = torch.eye(4, dtype=torch.complex64)[[0, 2, 1, 3]]
    return {"x": x, "h": h, "cx": cx, "cz": cz, "swap": swap}


def _rotation(rng: torch.Generator) -> torch.Tensor:
    angle_y, angle_z = torch.randn(2, generator=rng) / 2
    ry = torch.stack(
        [angle_y.cos(), -angle_y.sin(), angle_y.sin(), angle_y.cos()]
    ).reshape(2, 2)
    rz = torch.diag(torch.stack([(-1j * angle_z).exp(), (1j * angle_z).exp()]))
    return (rz @ ry.to(torch.complex64)).contiguous()


def gates_for(case: Case) -> list[Gate]:
    """Generate deterministic CPU complex64 gates for both engines and reference."""
    rng = torch.Generator().manual_seed(case.seed)
    fixed = _fixed_gates()
    x, h, cx, swap = fixed["x"], fixed["h"], fixed["cx"], fixed["swap"]
    n = case.wires
    gates: list[Gate] = []
    if case.family == "qft":
        gates.append(Gate((0,), x, "x"))
        for q in range(n):
            gates.append(Gate((q,), h, "h"))
            for j in range(q + 1, n):
                phase = torch.tensor([0.0, 0.0, 0.0, math.pi / (2 ** (j - q))])
                gates.append(
                    Gate(
                        (q, j),
                        torch.diag((1j * phase).exp()).to(torch.complex64),
                    )
                )
        for q in range(n // 2):
            gates.append(Gate((q, n - 1 - q), swap, "swap"))
        return gates
    if case.family in ("qaoa", "tfim"):
        gates.extend(Gate((q,), h, "h") for q in range(n))
        for _ in range(case.depth):
            gamma = float(torch.randn((), generator=rng))
            beta = float(torch.randn((), generator=rng)) / 2
            zz_diag = torch.tensor([1.0, -1.0, -1.0, 1.0])
            zz = torch.diag((-1j * gamma * zz_diag).exp()).to(torch.complex64)
            rx = (
                math.cos(beta) * torch.eye(2, dtype=torch.complex64)
                - 1j * math.sin(beta) * x
            )
            edges = [(q, q + 1) for q in range(n - 1)]
            if case.family == "qaoa":
                edges.append((0, n - 1))
            else:
                edges.extend((q, q + 2) for q in range(0, n - 2, 2))
            gates.extend(Gate(edge, zz) for edge in edges)
            gates.extend(Gate((q,), rx) for q in range(n))
        return gates
    for layer in range(case.depth):
        gates.extend(Gate((q,), _rotation(rng)) for q in range(n))
        if case.family == "brickwork":
            gates.extend(Gate((q, q + 1), cx, "cx") for q in range(layer % 2, n - 1, 2))
        elif case.family == "random":
            order = torch.randperm(n, generator=rng).tolist()
            gates.extend(
                Gate((order[p], order[p + 1]), cx, "cx")
                for p in range(layer % 2, n - 1, 2)
            )
        elif case.family == "swap":
            order = torch.randperm(n, generator=rng).tolist()
            gates.extend(
                Gate((order[p], order[p + n // 2]), swap, "swap") for p in range(n // 2)
            )
        else:
            raise AssertionError("unreachable family")
    return gates


def gate_digest(gates: list[Gate]) -> str:
    """Bind paired timings and baselines to ordered CPU complex64 inputs."""
    digest = hashlib.sha256()
    for gate in gates:
        matrix = gate.matrix
        if (
            matrix.dtype != torch.complex64
            or matrix.shape != (2 ** len(gate.wires),) * 2
        ):
            raise ValueError("Expected dense complex64 gate matrices")
        digest.update(json.dumps(gate.wires, separators=(",", ":")).encode("ascii"))
        for value in matrix.detach().resolve_conj().contiguous().reshape(-1).tolist():
            digest.update(struct.pack("<ff", value.real, value.imag))
    return digest.hexdigest()


def dense_reference(wires: int, gates: list[Gate]) -> torch.Tensor:
    """Independent complex128 dense evolution for the certified circuit width."""
    if not 8 <= wires <= 12:
        raise ValueError("Dense reference is restricted to 8 through 12 wires")
    state = torch.zeros([2] * wires, dtype=torch.complex128)
    state.flatten()[0] = 1
    for gate in gates:
        axes = list(gate.wires) + [q for q in range(wires) if q not in gate.wires]
        updated = gate.matrix.to(torch.complex128) @ state.permute(axes).reshape(
            2 ** len(gate.wires), -1
        )
        state = updated.reshape([2] * wires).permute(
            [axes.index(q) for q in range(wires)]
        )
    return state.flatten()


def prepare_execution(
    case: Case, gates: list[Gate], device: torch.device
) -> tuple[fq.Circuit, list[tuple[list[int], torch.Tensor]]]:
    """Create the FlagQuantum program and cuQuantum operands outside timing."""
    circuit = fq.Circuit(case.wires, device=device, dtype=torch.complex64)
    operands: list[tuple[list[int], torch.Tensor]] = []
    for gate in gates:
        matrix = gate.matrix.to(device=device, dtype=torch.complex64).contiguous()
        if gate.native is None:
            circuit.any(*gate.wires, matrix=matrix, name="prebuilt")
        else:
            circuit.gate(gate.native, gate.wires)
        operands.append(
            (
                list(gate.wires),
                matrix.reshape([2] * (2 * len(gate.wires))),
            )
        )
    return circuit, operands


def state_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    """Return normalized fidelity error and absolute squared-norm error."""
    if actual.shape != expected.shape or actual.ndim != 1:
        raise ValueError("Statevectors must be one-dimensional with equal length")
    actual = actual.to(torch.complex128)
    expected = expected.to(torch.complex128)
    actual_norm2 = float(torch.vdot(actual, actual).real)
    expected_norm2 = float(torch.vdot(expected, expected).real)
    denominator = actual_norm2 * expected_norm2
    if (
        not math.isfinite(actual_norm2)
        or not math.isfinite(expected_norm2)
        or actual_norm2 <= 0
        or expected_norm2 <= 0
    ):
        raise ValueError("Invalid statevector norm")
    overlap = torch.vdot(expected, actual).abs().square()
    fidelity = float((overlap / denominator).real)
    return {
        "fidelity": fidelity,
        "fidelity_error": abs(fidelity - 1.0),
        "norm_squared": actual_norm2,
        "norm_squared_error": abs(actual_norm2 - expected_norm2),
    }


def _flagquantum_vector(state: Any) -> torch.Tensor:
    return (
        state.to_statevector()[0]
        .detach()
        .to(device="cpu", dtype=torch.complex128)
        .reshape(-1)
    )


def _as_cpu_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", dtype=torch.complex128)
    get = getattr(value, "get", None)
    if callable(get):
        value = get()
    return torch.as_tensor(value, dtype=torch.complex128, device="cpu")


def _cuquantum_vector(sites: Any, n_wires: int) -> torch.Tensor:
    raw = list(sites)
    if len(raw) != n_wires:
        raise ValueError("cuQuantum output MPS has the wrong site count")
    tensors = [_as_cpu_tensor(site) for site in raw]
    normalized = [
        tensors[0].reshape(1, 2, -1),
        *(tensor.reshape(tensor.shape[0], 2, -1) for tensor in tensors[1:-1]),
        tensors[-1].reshape(tensors[-1].shape[0], 2, -1),
    ]
    state = normalized[0]
    for tensor in normalized[1:]:
        state = torch.tensordot(state, tensor, dims=([-1], [0]))
    return state.reshape(-1)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_flagquantum(
    circuit: fq.Circuit, cap: int, device: torch.device
) -> tuple[float, Any]:
    _synchronize(device)
    started = time.perf_counter()
    state = run_mps(
        circuit,
        device=device,
        max_bond=cap,
        cutoff=0.0,
    )
    _synchronize(device)
    return (time.perf_counter() - started) * 1000, state


def timed_cuquantum(
    case: Case,
    operands: list[tuple[list[int], torch.Tensor]],
    driver: str,
    device: torch.device,
) -> tuple[float, Any]:
    """Time the complete NetworkState forward from construction through output."""
    from cuquantum import tensornet
    from cuquantum.tensornet.experimental import MPSConfig, NetworkState

    options: dict[str, Any] = {"blocking": "auto"}
    execution: dict[str, Any] = {}
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    if hasattr(tensornet, "ExecutionCUDA"):
        execution["execution"] = tensornet.ExecutionCUDA(device_id=device_index)
    else:
        options["device_id"] = device_index
    _synchronize(device)
    started = time.perf_counter()
    network = NetworkState(
        [2] * case.wires,
        dtype="complex64",
        config=MPSConfig(
            max_extent=case.cap,
            algorithm=driver,
            canonical_center=None,
            abs_cutoff=None,
            rel_cutoff=None,
            discarded_weight_cutoff=None,
        ),
        options=tensornet.NetworkOptions(**options),
        **execution,
    )
    try:
        for targets, operand in operands:
            network.apply_tensor_operator(
                targets,
                operand,
                unitary=True,
                gradient=False,
            )
        result = network.compute_output_state()
        _synchronize(device)
        elapsed = (time.perf_counter() - started) * 1000
        return elapsed, result
    finally:
        network.free()


def _qualified(metrics: dict[str, float]) -> bool:
    return (
        math.isfinite(metrics["fidelity_error"])
        and math.isfinite(metrics["norm_squared_error"])
        and metrics["fidelity_error"] <= FIDELITY_TOL
        and metrics["norm_squared_error"] <= NORM_TOL
    )


def _rotated(items: list[str], offset: int) -> list[str]:
    if not items:
        return []
    shift = offset % len(items)
    return items[shift:] + items[:shift]


@torch.no_grad()
def _measure_case(
    case: Case,
    device: torch.device,
    *,
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    gates = gates_for(case)
    reference = dense_reference(case.wires, gates)
    reference_norm2 = float(torch.vdot(reference, reference).real)
    circuit, operands = prepare_execution(case, gates, device)
    row: dict[str, Any] = {
        "case": asdict(case),
        "name": case.name,
        "gate_count": len(gates),
        "gate_sha256": gate_digest(gates),
        "reference_norm_squared": reference_norm2,
        "engines": {},
        "errors": {},
        "qualified_cuquantum_drivers": [],
    }
    reference_valid = (
        math.isfinite(reference_norm2)
        and abs(reference_norm2 - 1.0) <= REFERENCE_NORM_TOL
    )
    vectors: dict[str, torch.Tensor] = {}
    fq_diagnostics: dict[str, Any] = {}
    try:
        _, state = timed_flagquantum(circuit, case.cap, device)
        vector = _flagquantum_vector(state)
        vectors["flagquantum"] = vector
        metrics = state_metrics(vector, reference)
        row["engines"]["flagquantum"] = {
            **metrics,
            "qualified": reference_valid and _qualified(metrics),
        }
        fq_diagnostics = {
            "saved_routing_swaps": int(state.saved_routing_swaps),
            "local_swap_count": int(state.local_swap_count),
            "truncation_records": len(state.truncation_records),
            "max_bond": int(state.max_bond),
        }
    except Exception as exc:  # Report unavailable engines without hiding failures.
        row["errors"]["flagquantum"] = f"{type(exc).__name__}: {exc}"
    row["flagquantum_diagnostics"] = fq_diagnostics

    for driver in DRIVERS:
        try:
            _, raw = timed_cuquantum(case, operands, driver, device)
            vector = _cuquantum_vector(raw, case.wires)
            metrics = state_metrics(vector, reference)
            record: dict[str, Any] = {
                **metrics,
                "qualified": reference_valid and _qualified(metrics),
            }
            if "flagquantum" in vectors:
                cross = state_metrics(vector, vectors["flagquantum"])
                record["cross_fidelity_error"] = cross["fidelity_error"]
                record["qualified"] = (
                    record["qualified"] and cross["fidelity_error"] <= FIDELITY_TOL
                )
            row["engines"].setdefault("cuquantum", {})[driver] = record
        except Exception as exc:  # Keep driver-specific refusal in the artifact.
            row["errors"][f"cuquantum.{driver}"] = f"{type(exc).__name__}: {exc}"

    qualified_drivers = [
        driver
        for driver in DRIVERS
        if row["engines"].get("cuquantum", {}).get(driver, {}).get("qualified", False)
    ]
    row["qualified_cuquantum_drivers"] = qualified_drivers
    flagquantum_ok = (
        row["engines"].get("flagquantum", {}).get("qualified", False)
        and reference_valid
    )
    row["accuracy_passed"] = flagquantum_ok and bool(qualified_drivers)

    samples: dict[str, list[float]] = {"flagquantum": []}
    samples.update({f"cuquantum.{driver}": [] for driver in qualified_drivers})
    if row["accuracy_passed"]:
        engines = ["flagquantum", *(f"cuquantum.{d}" for d in qualified_drivers)]
        for offset in range(warmup):
            for engine in _rotated(engines, offset):
                if engine == "flagquantum":
                    timed_flagquantum(circuit, case.cap, device)
                else:
                    driver = engine.removeprefix("cuquantum.")
                    timed_cuquantum(case, operands, driver, device)
        for offset in range(iterations):
            for engine in _rotated(engines, offset):
                if engine == "flagquantum":
                    elapsed, _ = timed_flagquantum(circuit, case.cap, device)
                else:
                    driver = engine.removeprefix("cuquantum.")
                    elapsed, _ = timed_cuquantum(case, operands, driver, device)
                samples[engine].append(elapsed)
        medians = {
            engine: statistics.median(values) for engine, values in samples.items()
        }
        fastest = min(
            qualified_drivers,
            key=lambda driver: medians[f"cuquantum.{driver}"],
        )
        speedup = medians[f"cuquantum.{fastest}"] / medians["flagquantum"]
        row["timing_complete"] = True
        row["samples_ms"] = samples
        row["median_ms"] = medians
        row["fastest_qualified_cuquantum"] = fastest
        row["speedup_vs_fastest_qualified_cuquantum"] = speedup
    else:
        row["timing_complete"] = False
        row["samples_ms"] = samples
        row["median_ms"] = {}
        row["fastest_qualified_cuquantum"] = None
        row["speedup_vs_fastest_qualified_cuquantum"] = None
    return row


def compare_baseline(
    report: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    """Require compatible certified history and at most a 5 percent slowdown."""
    identity_keys = (
        "schema_version",
        "manifest_sha256",
        "device_token",
        "distribution_semantics",
        "world_size",
        "local_world_size",
        "node_count",
        "torch_version",
        "cuda_version",
        "cuquantum_version",
        "reference_precision",
        "timing_scope",
        "flags",
        "warmup",
        "iterations",
        "drivers",
    )
    mismatches = [key for key in identity_keys if report.get(key) != baseline.get(key)]
    if report.get("fidelity_tolerance") != baseline.get("fidelity_tolerance"):
        mismatches.append("fidelity_tolerance")
    if report.get("norm_squared_tolerance") != baseline.get("norm_squared_tolerance"):
        mismatches.append("norm_squared_tolerance")
    for key in ("python_version", "platform", "hostname"):
        if report.get("environment", {}).get(key) != baseline.get(
            "environment", {}
        ).get(key):
            mismatches.append(f"environment.{key}")
    if mismatches:
        raise ValueError("Baseline mismatch: " + ", ".join(mismatches))
    if not baseline.get("summary", {}).get("accuracy_passed", False):
        raise ValueError("Baseline is not an accuracy-certified run")
    old_rows = baseline.get("results")
    new_rows = report.get("results")
    if not isinstance(old_rows, list) or not isinstance(new_rows, list):
        raise ValueError("Baseline comparison requires complete result lists")
    if len(old_rows) != len(new_rows) or not old_rows:
        raise ValueError("Baseline case count mismatch")
    latency_ratio: dict[str, float] = {}
    failed: list[str] = []
    for old, new in zip(old_rows, new_rows, strict=True):
        if (
            not isinstance(old, dict)
            or not isinstance(new, dict)
            or old.get("name") != new.get("name")
            or old.get("gate_sha256") != new.get("gate_sha256")
        ):
            raise ValueError("Baseline case identity or input digest mismatch")
        name = new["name"]
        for row in (old, new):
            samples = row.get("samples_ms", {}).get("flagquantum")
            if (
                not row.get("timing_complete", False)
                or not isinstance(samples, list)
                or len(samples) < MIN_CERTIFIED_ITERATIONS
                or not all(
                    type(value) in (int, float) and math.isfinite(value) and value > 0
                    for value in samples
                )
            ):
                raise ValueError(f"Invalid certified timing samples for {name}")
        old_median = statistics.median(old["samples_ms"]["flagquantum"])
        new_median = statistics.median(new["samples_ms"]["flagquantum"])
        ratio = new_median / old_median
        latency_ratio[name] = ratio
        if ratio > 1.0 + REGRESSION_FRACTION:
            failed.append(name)
    return {
        "compatible": True,
        "same_device_verified": True,
        "regression_threshold_fraction": REGRESSION_FRACTION,
        "flagquantum_latency_ratio": latency_ratio,
        "failed_cases": failed,
        "passed": not failed,
    }


def _environment_record() -> dict[str, Any]:
    try:
        package_version: str | None = metadata.version("flagquantum")
    except metadata.PackageNotFoundError:
        package_version = None
    cuda_version = torch.version.cuda
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "hostname": platform.node(),
        "torch_version": torch.__version__,
        "cuda_version": cuda_version,
        "flagquantum_version": package_version,
        "command": sys.argv,
    }


def _device_record(device: torch.device) -> tuple[dict[str, Any], str]:
    if device.type != "cuda":
        raise ValueError("Certified comparison requires a CUDA device")
    properties = torch.cuda.get_device_properties(device)
    identity = "|".join(
        (
            str(properties.uuid),
            str(properties.name),
            str(properties.total_memory),
            str(properties.major),
            str(properties.minor),
            str(properties.multi_processor_count),
        )
    )
    token = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    record = {
        "index": device.index,
        "name": str(properties.name),
        "total_memory_bytes": int(properties.total_memory),
        "compute_capability": f"{properties.major}.{properties.minor}",
        "multi_processor_count": int(properties.multi_processor_count),
    }
    return record, token


def _single_device_scope(device: torch.device) -> dict[str, Any]:
    """State the local benchmark boundary without implying sharded scaling."""
    return {
        "distribution_semantics": "single_device_fast_path",
        "world_size": 1,
        "local_world_size": 1,
        "node_count": 1,
        "rank_placement": [
            {
                "rank": 0,
                "node": 0,
                "local_rank": 0,
                "device": device.index,
            }
        ],
        "communication_bytes": 0,
        "scalability_claim_allowed": False,
        "scalability_blockers": [
            "single_device_measurement",
            "no_sharded_multi_device_execution",
        ],
    }


def configure_environment(
    profile: str, route_mode: str, extra_flags: list[str]
) -> dict[str, str]:
    """Clear conflicting MPS switches and record the exact measured profile."""
    for key in list(os.environ):
        if key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_")):
            del os.environ[key]
    if profile == "tuned":
        os.environ.update(TUNED_FLAGS)
    elif profile != "default":
        raise ValueError(f"Unknown profile {profile!r}")
    os.environ["FQ_MPS_EXACT_ROUTE"] = route_mode
    for item in extra_flags:
        key, separator, value = item.partition("=")
        if (
            separator != "="
            or not key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_"))
            or not value
        ):
            raise ValueError(f"Invalid MPS flag override {item!r}")
        os.environ[key] = value
    return {
        key: os.environ[key]
        for key in sorted(os.environ)
        if key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_"))
    }


def validate_source_revision(value: str | None) -> str:
    """Require an explicit full commit for a reproducible certified run."""
    if value is None or FULL_REVISION.fullmatch(value) is None:
        raise ValueError("source revision must be a full lowercase Git commit")
    return value


def build_summary(
    results: list[dict[str, Any]],
    *,
    iterations: int,
    regression: dict[str, Any] | None,
) -> dict[str, Any]:
    ratios = [
        row["speedup_vs_fastest_qualified_cuquantum"]
        for row in results
        if row.get("speedup_vs_fastest_qualified_cuquantum") is not None
    ]
    complete = len(ratios) == len(results) and bool(results)
    geomean = statistics.geometric_mean(ratios) if complete else None
    certified = complete and iterations >= MIN_CERTIFIED_ITERATIONS
    return {
        "cases_total": len(results),
        "cases_accuracy_passed": sum(
            bool(row.get("accuracy_passed")) for row in results
        ),
        "accuracy_passed": all(bool(row.get("accuracy_passed")) for row in results)
        and bool(results),
        "timing_complete": complete,
        "certified_set_complete": certified,
        "cuquantum_geomean_speedup": geomean,
        "cuquantum_minimum_speedup": min(ratios) if ratios else None,
        "single_node_target": TARGET_SPEEDUP,
        "single_node_target_met": (
            certified and geomean is not None and geomean >= TARGET_SPEEDUP
        ),
        "regression": regression,
        "regression_passed": (
            None if regression is None else bool(regression["passed"])
        ),
        "scalability_claim_allowed": False,
        "arbitrary_circuit_claim_allowed": False,
        "release_gate_allowed": False,
        "claim_scope": (
            "Single-device, fixed exact-state suite only. This does not certify "
            "approximate trajectories, arbitrary circuits, multi-GPU or "
            "multi-node scaling, or a release-wide performance claim."
        ),
    }


def _reference_only(suite: Suite) -> int:
    rows = []
    for case in suite.cases:
        gates = gates_for(case)
        reference = dense_reference(case.wires, gates)
        norm2 = float(torch.vdot(reference, reference).real)
        rows.append(
            {
                "name": case.name,
                "gate_count": len(gates),
                "gate_sha256": gate_digest(gates),
                "reference_norm_squared": norm2,
                "valid": math.isfinite(norm2)
                and abs(norm2 - 1.0) <= REFERENCE_NORM_TOL,
            }
        )
    print(json.dumps({"cases": rows}, indent=2, sort_keys=True))
    return 0 if all(row["valid"] for row in rows) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--source-revision",
        help="Full lowercase Git commit of the measured FlagQuantum snapshot",
    )
    parser.add_argument(
        "--device", default="cuda:0", help="CUDA device used by both engines"
    )
    parser.add_argument(
        "--profile",
        choices=("tuned", "default"),
        default="tuned",
        help="Measured MPS kernel profile or clean library defaults",
    )
    parser.add_argument(
        "--route-mode",
        choices=("auto", "0", "1"),
        default="auto",
    )
    parser.add_argument(
        "--flag",
        action="append",
        default=[],
        metavar="FQ_MPS_NAME=VALUE",
        help="Explicit MPS environment override included in baseline identity",
    )
    parser.add_argument(
        "--reference-only",
        action="store_true",
        help="Validate deterministic inputs and dense references without CUDA",
    )
    args = parser.parse_args()
    if args.baseline and args.baseline.resolve() == args.output.resolve():
        parser.error("Use separate baseline and output files")
    suite = load_suite(args.manifest)
    if args.reference_only:
        return _reference_only(suite)
    try:
        source_revision = validate_source_revision(args.source_revision)
    except ValueError as exc:
        parser.error(str(exc))
    flags = configure_environment(args.profile, args.route_mode, args.flag)
    device = torch.device(args.device)
    if not torch.cuda.is_available():
        parser.error("Certified comparison requires CUDA")
    device_record, device_token = _device_record(device)
    try:
        import cuquantum
    except Exception as exc:
        parser.error(f"cuQuantum is unavailable: {type(exc).__name__}: {exc}")
    cuquantum_version = str(getattr(cuquantum, "__version__", "unknown"))
    baseline = (
        json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    )
    with torch.no_grad():
        results = [
            _measure_case(
                case,
                device,
                warmup=suite.warmup,
                iterations=suite.iterations,
            )
            for case in suite.cases
        ]
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_revision": source_revision,
        "manifest": str(args.manifest),
        "manifest_sha256": suite.manifest_sha256,
        "timestamp_utc": timestamp,
        "environment": _environment_record(),
        "device": device_record,
        "device_token": device_token,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuquantum_version": cuquantum_version,
        "warmup": suite.warmup,
        "iterations": suite.iterations,
        "drivers": list(suite.drivers),
        "fidelity_tolerance": FIDELITY_TOL,
        "norm_squared_tolerance": NORM_TOL,
        "reference_precision": "cpu_complex128_dense",
        "timing_scope": "complete_forward_call_including_state_and_operator_setup",
        "flags": flags,
        "results": results,
        **_single_device_scope(device),
    }
    regression = None
    if baseline is not None:
        try:
            regression = compare_baseline(report, baseline)
        except ValueError as exc:
            report["summary"] = build_summary(
                results,
                iterations=suite.iterations,
                regression=None,
            )
            report["baseline_error"] = str(exc)
            report["summary"]["regression_passed"] = False
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print(f"Baseline rejected: {exc}", file=sys.stderr)
            return 1
    report["summary"] = build_summary(
        results,
        iterations=suite.iterations,
        regression=regression,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    passed = report["summary"]["certified_set_complete"] and (
        regression is None or regression["passed"]
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
