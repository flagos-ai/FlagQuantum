"""Compare register-resident gate tiles with the standard Triton CUDA route."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from functools import partial, wraps
from random import Random
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import torch
import triton

import flagquantum as fq
from flagquantum.runtime.execution_plan_contract import plan_program
from flagquantum.runtime.executors.statevector import triton_local
from flagquantum.simulation.kernels.triton.statevector.tiles import (
    amplitude as amplitude_tile,
)
from flagquantum.simulation.statevector.triton import program as triton_program


@dataclass(frozen=True)
class Case:
    name: str
    qubits: int
    family: str
    layers: int = 8


_CASES = (
    Case("two-wire-local", 24, "two"),
    Case("three-wire-local", 24, "three"),
    Case("three-wire-strided", 25, "strided"),
    Case("three-wire-parallel-control", 24, "parallel"),
    Case("three-wire-alternating", 24, "alternating"),
    Case("three-wire-wide", 27, "three", layers=4),
    Case("shuffled-couplings", 24, "shuffled"),
    Case("broad-cnot-control", 24, "cnot"),
)


# These circuits are separate from the launch calibration and the prototype cases.
_HOLDOUT_CASES = (
    Case("holdout-coupled-pairs", 24, "holdout-pairs", layers=13),
    Case("holdout-drifting-triplets", 25, "holdout-drift", layers=18),
    Case("holdout-low-bits", 26, "holdout-low", layers=15),
    Case("holdout-dense-blocks", 24, "holdout-dense", layers=14),
    Case("holdout-cnot-chain", 26, "cnot", layers=12),
    Case("holdout-deep-cold", 27, "holdout-deep", layers=180),
)


def build_circuit(case: Case) -> fq.Circuit:
    rng = Random(87296)
    n = case.qubits
    circuit = fq.Circuit(n, dtype=torch.complex64)
    for wire in range(n):
        circuit.h(wire)
    if case.family == "cnot":
        for layer in range(case.layers):
            for first in range(n - 1):
                circuit.cx(first, (first + 1 + 2 * layer) % n)
        return circuit
    if case.family.startswith("holdout-"):
        for layer in range(case.layers):
            angle = 0.22 + 0.019 * (layer % 11)
            if case.family == "holdout-pairs":
                first = (3 * (layer // 3) + 2) % (n - 1)
                second = first + 1
                circuit.ry(first, angle)
                circuit.cx(second, first)
                circuit.rx(first, -angle)
                circuit.rzz(second, first, angle / 3)
                circuit.ry(second, 1.2 * angle)
                continue
            if case.family == "holdout-drift":
                first = (3 * (layer // 2) + 2) % n
                second, third = (first + 4) % n, (first + 9) % n
            elif case.family == "holdout-low":
                first, second, third = n - 3, n - 1, n - 2
            else:
                first, second, third = 3, n // 2, n - 4
            circuit.rx(second, angle)
            if case.family == "holdout-dense":
                circuit.rxx(first, second, angle)
                circuit.ry(first, angle / 4)
                circuit.ryy(second, third, -angle)
                circuit.rx(third, 0.7 * angle)
                circuit.rxx(third, first, 0.8 * angle)
            else:
                circuit.cx(second, first)
                circuit.ry(first, angle / 2)
                circuit.cz(third, first)
                circuit.rx(third, -angle)
                circuit.rzz(second, third, angle / 5)
                circuit.ry(second, -angle)
        return circuit
    for layer in range(case.layers):
        angle = 0.19 + layer * 0.027
        if case.family == "two":
            first = 0
            second = first + 1
            circuit.ry(first, angle)
            circuit.cx(first, second)
            circuit.rx(second, -angle)
            circuit.cz(second, first)
            circuit.ry(first, -angle / 2)
            circuit.rzz(second, first, angle / 2)
            circuit.rx(second, angle / 4)
            continue
        if case.family == "shuffled":
            first, second, third = rng.sample(range(n), 3)
        elif case.family == "strided":
            first, second, third = 0, n - 1, n // 2
        else:
            first = (3 * layer) % (n - 2) if case.family == "parallel" else 1
            second, third = first + 1, first + 2
        circuit.ry(first, angle)
        if case.family == "alternating" and layer % 2:
            circuit.cx(second, first)
            circuit.ry(second, -angle)
            circuit.cx(third, second)
        else:
            circuit.cx(first, second)
            circuit.rx(second, -angle)
            circuit.cz(second, third)
        circuit.ry(third, -angle / 2)
        circuit.rzz(third, first, angle / 2)
        circuit.rx(first, angle / 4)
    return circuit


def measure(
    replay: Callable[[], torch.Tensor], device: torch.device
) -> tuple[float, float, torch.Tensor]:
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    torch.cuda.synchronize(device)
    started = perf_counter()
    start.record()
    state = replay()
    end.record()
    end.synchronize()
    return 1000 * (perf_counter() - started), start.elapsed_time(end), state


def count_state_passes(replay: Callable[[], torch.Tensor]) -> dict[str, int]:
    counts: Counter[str] = Counter()

    def count(
        name: str, launch: Callable[..., torch.Tensor]
    ) -> Callable[..., torch.Tensor]:
        @wraps(launch)
        def tracked(*args: Any, **kwargs: Any) -> torch.Tensor:
            counts[name] += 1
            return launch(*args, **kwargs)

        return tracked

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                triton_local,
                "materialize_product_subsystem",
                count(
                    "materialize_product_subsystem",
                    triton_local.materialize_product_subsystem,
                ),
            )
        )
        for name in (
            "materialize_product_prefix",
            "_launch",
            "_launch_dense_region",
            "_launch_dense_matmul",
            "_launch_cx_region",
            "_launch_diagonal_region",
            "_launch_rz_cx_ry_cx",
            "_launch_two_local_matrices",
        ):
            stack.enter_context(
                patch.object(
                    triton_program, name, count(name, getattr(triton_program, name))
                )
            )
        stack.enter_context(
            patch.object(
                amplitude_tile,
                "launch_amplitude_tile",
                count("amplitude_tile", amplitude_tile.launch_amplitude_tile),
            )
        )
        replay()
    return dict(counts)


_MODES = {
    "baseline": {"tile_fusion": False},
    "auto": {},
    "contiguous": {"tile_fusion": True},
    "dependency-specialized": {"tile_fusion": True, "dependency_tiles": True},
    "dependency-generic": {
        "tile_fusion": True,
        "dependency_tiles": True,
        "runtime_tile_gates": True,
    },
}


class _TrackTileBinaries:
    def __init__(self, kernel: Any, binaries: set[str]) -> None:
        self.kernel = kernel
        self.binaries = binaries

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., Any]:
        launch = self.kernel[grid]

        @wraps(launch)
        def tracked(*args: Any, **kwargs: Any) -> Any:
            compiled = launch(*args, **kwargs)
            self.binaries.add(compiled.hash)
            return compiled

        return tracked


def _measure_first(
    replay: Callable[[], torch.Tensor], device: torch.device, binaries: set[str]
) -> tuple[float, float, torch.Tensor]:
    with ExitStack() as stack:
        for name in (
            "_apply_amplitude_tile",
            "_apply_runtime_amplitude_tile",
        ):
            stack.enter_context(
                patch.object(
                    amplitude_tile,
                    name,
                    _TrackTileBinaries(getattr(amplitude_tile, name), binaries),
                )
            )
        return measure(replay, device)


def run_case(
    case: Case,
    device: torch.device,
    repeats: int,
    modes: tuple[str, ...],
    seen_binaries: set[str],
) -> dict[str, object]:
    circuit = build_circuit(case)
    options = fq.ExecutionOptions(backend="triton", device=str(device))
    started = perf_counter()
    plan = fq.plan(circuit, options=options)
    plan_ms = 1000 * (perf_counter() - started)

    def replay(mode: str) -> torch.Tensor:
        mode_override = (
            nullcontext()
            if mode == "auto"
            else patch.object(
                triton_local,
                "evolve_matrix_program",
                partial(triton_program.evolve_matrix_program, **_MODES[mode]),
            )
        )
        execute_override = (
            nullcontext()
            if mode == "auto"
            else patch.object(
                triton_local,
                "execute_local_triton",
                partial(
                    triton_local.execute_local_triton,
                    dense_fusion=False,
                    product_prefix=False,
                ),
            )
        )
        with mode_override, execute_override, torch.no_grad():
            return fq.run(plan).statevector()

    replays = {mode: partial(replay, mode) for mode in modes}
    first: dict[str, dict[str, float | int]] = {}
    errors: dict[str, float] = {}
    reference = None
    for name, execute in replays.items():
        binaries: set[str] = set()
        wall, event, actual = _measure_first(execute, device, binaries)
        first[name] = {
            "wall_ms": wall,
            "plan_plus_replay_ms": plan_ms + wall,
            "cuda_event_ms": event,
            "tile_binaries_used": len(binaries),
            "new_tile_binaries_in_process": len(binaries - seen_binaries),
        }
        seen_binaries.update(binaries)
        if name == "baseline":
            reference = actual
        else:
            if reference is None:
                reference = replay("baseline")
            torch.testing.assert_close(actual, reference, atol=2e-6, rtol=5e-5)
            errors[name] = torch.linalg.vector_norm(actual - reference).item()
            if errors[name] > 3e-5:
                raise AssertionError(f"{name} statevector L2 error {errors[name]}")
        del actual
    del reference

    counts = {name: count_state_passes(execute) for name, execute in replays.items()}
    samples: dict[str, list[tuple[float, float]]] = {name: [] for name in replays}
    for iteration in range(repeats):
        order = replays if iteration % 2 == 0 else reversed(replays)
        for name in order:
            wall, event, state = measure(replays[name], device)
            del state
            samples[name].append((wall, event))
    warm = {
        name: {
            "wall_ms": median(row[0] for row in times),
            "cuda_event_ms": median(row[1] for row in times),
        }
        for name, times in samples.items()
    }
    comparison = {}
    if {"baseline", "auto", "dependency-generic"} <= set(warm):
        fastest = min(
            ("baseline", "dependency-generic"), key=lambda mode: warm[mode]["wall_ms"]
        )
        comparison = {
            "fastest_warm_candidate": fastest,
            "auto_warm_gap_pct": 100
            * (warm["auto"]["wall_ms"] / warm[fastest]["wall_ms"] - 1),
            "auto_warm_selected_tiles": counts["auto"].get("amplitude_tile", 0) > 0,
        }
    return {
        "case": case.name,
        "qubits": case.qubits,
        "layers": case.layers,
        "instructions": len(plan_program(plan).instructions),
        "plan_ms": plan_ms,
        "first_replay": first,
        "warm_median": warm,
        "warm_samples_wall_and_cuda_event_ms": samples,
        "warm_speedup": {
            mode: warm["baseline"]["wall_ms"] / warm[mode]["wall_ms"]
            for mode in modes
            if mode != "baseline" and "baseline" in warm
        },
        "state_passes": counts,
        "logical_state_pass_bytes": {
            name: 16 * (1 << case.qubits) * sum(launches.values())
            for name, launches in counts.items()
        },
        "statevector_l2_error": errors,
        **comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument(
        "--case",
        action="append",
        choices=[case.name for case in (*_CASES, *_HOLDOUT_CASES)],
    )
    parser.add_argument("--mode", action="append", choices=tuple(_MODES)[1:])
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--isolated-mode", choices=tuple(_MODES))
    args = parser.parse_args()
    if args.isolated_mode is not None and (args.case is None or len(args.case) != 1):
        parser.error("--isolated-mode requires exactly one --case")
    if args.isolated_mode is not None:
        modes = (args.isolated_mode,)
    elif args.mode is not None:
        modes = ("baseline", *dict.fromkeys(args.mode))
    elif args.holdout:
        modes = ("baseline", "auto", "dependency-generic")
    else:
        modes = tuple(_MODES)
    cases = (
        (*_CASES, *_HOLDOUT_CASES)
        if args.case is not None
        else _HOLDOUT_CASES
        if args.holdout
        else _CASES
    )
    seen_binaries: set[str] = set()
    device = torch.device(args.device)
    if device.type != "cuda" or args.repeats < 3:
        parser.error("use a CUDA device and at least three repeats")
    with torch.cuda.device(device):
        torch.ones((1024,), device=device).sum().item()
        print(
            json.dumps(
                {
                    "gpu": torch.cuda.get_device_name(device),
                    "torch": torch.__version__,
                    "triton": triton.__version__,
                    "repeats": args.repeats,
                    "modes": modes,
                    "first_replay": "first for this plan and mode, disk JIT cache may exist",
                    "state_bytes": "one complex64 read and write per amplitude per state pass",
                }
            ),
            flush=True,
        )
        for case in cases:
            if args.case is None or case.name in args.case:
                print(
                    json.dumps(
                        run_case(case, device, args.repeats, modes, seen_binaries)
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
