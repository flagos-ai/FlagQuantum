"""Matched Torch/Triton/JAX QNG geometry benchmark on the canonical HVA."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from importlib import metadata
from pathlib import Path
from typing import Any

import torch
from flagquantum_benchmarks.contract import runtime_metadata, write_json_atomic

from benchmarks.qng_hva_ablation import run_case
from benchmarks.qng_hva_geometry import UnsupportedRouteError, Workload
from benchmarks.training_comparison import ROOT, digest, source_identity

SCHEMA = "flagquantum.qng_backend_comparison.v1"
PROTOCOL = ROOT / "benchmarks/manifests/qng_backend_comparison_cuda_v1.json"


def _installed(name: str) -> bool:
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def _source_identity(protocol_path: Path) -> dict[str, Any]:
    try:
        source = source_identity(protocol_path)
    except Exception:
        version = metadata.version
        source = {
            "code_version": os.environ.get("FQ_BENCHMARK_REVISION", "unknown"),
            "dirty": os.environ.get("FQ_BENCHMARK_SOURCE_DIRTY", "1") == "1",
            "protocol_sha256": digest(protocol_path),
            "producer_sha256": {},
            "versions": {
                name: version(name)
                for name in ("torch", "numpy", "jax", "jaxlib")
                if _installed(name)
            },
        }
    for name in (
        "benchmarks/qng_backend_comparison.py",
        "benchmarks/qng_hva_ablation.py",
        "benchmarks/qng_hva_geometry.py",
        "benchmarks/qng_hva_jax.py",
        "benchmarks/qng_hva_time_to_accuracy.py",
    ):
        source["producer_sha256"][name] = digest(ROOT / name)
    try:
        source["versions"]["triton"] = metadata.version("triton")
    except metadata.PackageNotFoundError:
        source["versions"]["triton"] = None
    return source


def _metadata(
    protocol_path: Path, protocol: dict[str, Any], *, smoke: bool
) -> dict[str, Any]:
    return runtime_metadata(
        runner="qng_backend_comparison",
        schema=SCHEMA,
        source=_source_identity(protocol_path),
        protocol=protocol,
        smoke=smoke,
        scalability_claim_allowed=False,
        execution_semantics="single_device_fast_path",
        benchmark_evidence_class="comparison_non_release",
    )


def _case_name(qubits: int, depth: int, method: str, seed: int) -> str:
    return f"q{qubits}-d{depth}-{method}-{seed}"


def _worker(args: argparse.Namespace) -> int:
    protocol_path = Path(args.protocol).resolve()
    protocol = json.loads(protocol_path.read_text())
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    metadata = _metadata(protocol_path, protocol, smoke=args.smoke)
    workload = Workload(
        args.qubits, args.depth, protocol["precision"], protocol["device"]
    )
    try:
        result = run_case(
            protocol,
            workload,
            args.method,
            args.seed,
            smoke=args.smoke,
        )
    except UnsupportedRouteError as exc:
        result = {"status": "unsupported", "error": str(exc)}
    except Exception as exc:
        traceback.print_exc()
        result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    write_json_atomic(args.output, {**metadata, **result})
    return int(result["status"] == "failed")


def _campaign(args: argparse.Namespace) -> int:
    protocol_path = Path(args.protocol).resolve()
    protocol = json.loads(protocol_path.read_text())
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    metadata = _metadata(protocol_path, protocol, smoke=args.smoke)
    shapes = protocol["workloads"][:1] if args.smoke else protocol["workloads"]
    seeds = protocol["seeds"][:1] if args.smoke else protocol["seeds"]
    cases: list[dict[str, Any]] = []
    for shape in shapes:
        for method in protocol["methods"]:
            for seed in seeds:
                name = _case_name(shape["qubits"], shape["depth"], method, seed)
                result_path = output / f"{name}.json"
                log_path = output / f"{name}.log"
                command = [
                    sys.executable,
                    "-m",
                    "benchmarks.qng_backend_comparison",
                    "--worker",
                    "--protocol",
                    str(protocol_path),
                    "--method",
                    method,
                    "--qubits",
                    str(shape["qubits"]),
                    "--depth",
                    str(shape["depth"]),
                    "--seed",
                    str(seed),
                    "--output",
                    str(result_path),
                ]
                if args.smoke:
                    command.append("--smoke")
                environment = dict(
                    os.environ,
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                )
                started = time.perf_counter()
                print(f"Starting {name}", flush=True)
                status = "failed"
                with tempfile.TemporaryDirectory(prefix="fq-qng-triton-") as cache:
                    if protocol["device"] == "cuda":
                        environment["TRITON_CACHE_DIR"] = cache
                    try:
                        with log_path.open("w") as log:
                            completed = subprocess.run(
                                command,
                                cwd=ROOT,
                                env=environment,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                timeout=protocol["case_timeout_seconds"],
                                check=False,
                            )
                        if result_path.exists():
                            result = json.loads(result_path.read_text())
                            if (
                                result["protocol"] != protocol
                                or result["source"] != metadata["source"]
                            ):
                                raise ValueError(
                                    "worker changed frozen source/protocol"
                                )
                            status = result["status"]
                            if completed.returncode and status == "completed":
                                status = "failed"
                        if completed.returncode:
                            status = "failed" if status == "completed" else status
                    except subprocess.TimeoutExpired:
                        status = "timeout"
                    except Exception:
                        traceback.print_exc()
                        status = "failed"
                cases.append(
                    {
                        "case": name,
                        "status": status,
                        "result": result_path.name,
                        "process_wall_seconds": time.perf_counter() - started,
                        "qubits": shape["qubits"],
                        "depth": shape["depth"],
                        "method": method,
                        "seed": seed,
                    }
                )
                write_json_atomic(output / "summary.json", {**metadata, "cases": cases})
    write_json_atomic(output / "freeze.json", metadata)
    return int(any(case["status"] in ("failed", "timeout") for case in cases))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--method", default="reverse_jacobian")
    parser.add_argument("--qubits", type=int, default=4)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args(argv)
    return _worker(args) if args.worker else _campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
