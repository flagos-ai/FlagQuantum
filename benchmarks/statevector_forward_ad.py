"""A800 probe for native Triton statevector forward-AD kernels."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch

import flagquantum.simulation.kernels.triton.statevector.gates as gates


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@contextmanager
def _disabled_dispatch(name: str):
    original = getattr(gates, name)
    setattr(gates, name, lambda *args, **kwargs: None)
    try:
        yield
    finally:
        setattr(gates, name, original)


@contextmanager
def _module_flag(name: str, value: bool):
    original = getattr(gates, name)
    setattr(gates, name, value)
    try:
        yield
    finally:
        setattr(gates, name, original)


def _measure(function, warmup: int, repeats: int) -> dict[str, object]:
    for _ in range(warmup):
        output = function()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        output = function()
        torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - started) / 1e3)
    return {
        "raw_microseconds": samples,
        "median_microseconds": statistics.median(samples),
        "output": output,
    }


def _matrix_case(
    n_qubits: int,
    qubit: int,
    warmup: int,
    repeats: int,
    seed: int,
) -> dict[str, object]:
    torch.manual_seed(seed)
    state = torch.randn(1, 1 << n_qubits, dtype=torch.complex64, device="cuda")
    matrix = torch.randn(2, 2, dtype=torch.complex64, device="cuda")
    state_direction = torch.randn_like(state)
    matrix_direction = torch.randn_like(matrix)

    def forward() -> torch.Tensor:
        _, tangent = torch.func.jvp(
            lambda values, operator: gates.single_qubit_matrix(
                values,
                operator,
                qubit=qubit,
                n_qubits=n_qubits,
            ),
            (state, matrix),
            (state_direction, matrix_direction),
        )
        return tangent

    cold_started = time.perf_counter_ns()
    forward()
    torch.cuda.synchronize()
    cold_microseconds = (time.perf_counter_ns() - cold_started) / 1e3
    with _module_flag("_FUNCTORCH_NATIVE_SINGLE_QUBIT_MATRIX", True):
        native = _measure(forward, warmup, repeats)
    with _module_flag("_FUNCTORCH_NATIVE_SINGLE_QUBIT_MATRIX", False):
        fallback = _measure(forward, warmup, repeats)

    max_abs_error = float((native["output"] - fallback["output"]).abs().max())
    if max_abs_error > 3e-5:
        raise RuntimeError(f"single-qubit tangent mismatch: {max_abs_error}")
    native_time = float(native["median_microseconds"])
    fallback_time = float(fallback["median_microseconds"])
    return {
        "kind": "single_qubit_matrix",
        "n_qubits": n_qubits,
        "qubit": qubit,
        "batch": 1,
        "state_dtype": "complex64",
        "parameter_dtype": "float32",
        "state_and_matrix_tangents": True,
        "cold_microseconds": cold_microseconds,
        "max_abs_native_fallback_error": max_abs_error,
        "native": {key: value for key, value in native.items() if key != "output"},
        "functional_fallback": {
            key: value for key, value in fallback.items() if key != "output"
        },
        "fallback_over_native": fallback_time / native_time,
    }


def _cx_case(
    n_qubits: int,
    length: int,
    warmup: int,
    repeats: int,
    seed: int,
) -> dict[str, object]:
    if length < gates._FUNCTORCH_NATIVE_CX_MIN_SEQUENCE:
        raise ValueError("CX benchmark cases must select the native route")
    torch.manual_seed(seed + length)
    state = torch.randn(1, 1 << n_qubits, dtype=torch.complex64, device="cuda")
    state_direction = torch.randn_like(state)
    wires = [(index % n_qubits, (index + 1) % n_qubits) for index in range(length)]
    control_masks = torch.tensor(
        [1 << control for control, _ in wires], dtype=torch.int64, device="cuda"
    )
    target_masks = torch.tensor(
        [1 << target for _, target in wires], dtype=torch.int64, device="cuda"
    )

    def forward() -> torch.Tensor:
        _, tangent = torch.func.jvp(
            lambda values: gates.cx_sequence(
                values,
                control_masks=control_masks,
                target_masks=target_masks,
                reverse_control_masks=control_masks.flip(0),
                reverse_target_masks=target_masks.flip(0),
                n_qubits=n_qubits,
            ),
            (state,),
            (state_direction,),
        )
        return tangent

    cold_started = time.perf_counter_ns()
    forward()
    torch.cuda.synchronize()
    cold_microseconds = (time.perf_counter_ns() - cold_started) / 1e3
    native = _measure(forward, warmup, repeats)

    with _disabled_dispatch("_functorch_forward_ad_cx_sequence"):
        fallback = _measure(forward, warmup, repeats)

    max_abs_error = float((native["output"] - fallback["output"]).abs().max())
    if max_abs_error > 3e-5:
        raise RuntimeError(f"CX tangent mismatch: {max_abs_error}")
    native_time = float(native["median_microseconds"])
    fallback_time = float(fallback["median_microseconds"])
    return {
        "kind": "cx_sequence",
        "n_qubits": n_qubits,
        "cx_gates": length,
        "batch": 1,
        "state_dtype": "complex64",
        "state_tangent_only": True,
        "cold_microseconds": cold_microseconds,
        "max_abs_native_fallback_error": max_abs_error,
        "native": {key: value for key, value in native.items() if key != "output"},
        "functional_fallback": {
            key: value for key, value in fallback.items() if key != "output"
        },
        "fallback_over_native": fallback_time / native_time,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--source-label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive")

    cases: list[dict[str, object]] = []
    for n_qubits, qubit in ((16, 7), (22, 10)):
        cases.append(
            _matrix_case(
                n_qubits,
                qubit,
                args.warmup,
                args.repeats,
                args.seed,
            )
        )
    for n_qubits, length in ((16, 8), (16, 16), (22, 16)):
        cases.append(
            _cx_case(
                n_qubits,
                length,
                args.warmup,
                args.repeats,
                args.seed,
            )
        )

    keys = ("kind", "n_qubits", "qubit", "cx_gates")
    summary = [
        {
            **{key: case[key] for key in keys if key in case},
            "native_median_microseconds": case["native"]["median_microseconds"],
            "fallback_median_microseconds": case["functional_fallback"][
                "median_microseconds"
            ],
            "fallback_over_native": case["fallback_over_native"],
            "max_abs_native_fallback_error": case["max_abs_native_fallback_error"],
        }
        for case in cases
    ]
    gates_path = Path(gates.__file__).resolve()
    payload = {
        "schema": "flagquantum.statevector_forward_ad.v1",
        "execution_semantics": "single_device_fast_path",
        "scalability_claim_allowed": False,
        "source_label": args.source_label,
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gates_sha256": hashlib.sha256(gates_path.read_bytes()).hexdigest(),
        "host": platform.node(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": _package_version("triton"),
        "device": torch.cuda.get_device_name(0),
        "device_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "timing_scope": (
            "Synchronized wall time for torch.func.jvp plus the selected gate "
            "forward, excluding warmup and JSON output."
        ),
        "summary": summary,
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
