"""Evaluate Triton diagonal scheduling on circuits outside the calibration set."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from random import Random
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import torch
import triton

import flagquantum as fq
import flagquantum.simulation.statevector.triton.schedule as scheduling
from flagquantum.runtime.execution_plan_contract import plan_program
from flagquantum.simulation.statevector.triton.cost import cuda_launch_costs


@dataclass(frozen=True)
class Case:
    name: str
    qubits: int
    depth: int
    seed: int
    family: str
    gradients: bool = False


_CASES = (
    Case("irregular-sparse", 24, 13, 2311, "irregular"),
    Case("irregular-dense", 24, 17, 5407, "dense"),
    Case("irregular-reversed", 25, 18, 7291, "reversed"),
    Case("mixed-barriers", 24, 19, 10453, "mixed"),
    Case("dependent-diagonals", 24, 22, 12511, "dependent"),
    Case("rotation-cnot", 24, 19, 6977, "rotation"),
    Case("mixed-wide", 26, 11, 86003, "mixed"),
    Case("irregular-wide", 27, 11, 41779, "irregular"),
    Case("low-address-bits", 25, 21, 54139, "low-bits"),
    Case("named-angle-gradient", 24, 9, 8761, "mixed", gradients=True),
)


# Selected by model disagreement before collecting any replay timings.
_DISAGREEMENT_CASES = (
    Case("disagreement-mixed", 25, 20, 424634, "mixed"),
    Case("disagreement-irregular", 24, 14, 24091, "irregular"),
    Case("disagreement-wide", 26, 14, 403555, "mixed"),
    Case("disagreement-layout", 24, 12, 756068, "low-bits"),
    Case("disagreement-layout-deep", 24, 13, 303918, "low-bits"),
    Case("disagreement-threshold", 26, 15, 368589, "low-bits"),
    Case("disagreement-layout-wide", 25, 13, 650479, "low-bits"),
    Case("disagreement-irregular-deep", 24, 22, 402381, "irregular"),
    Case("disagreement-fresh-threshold", 25, 13, 49251, "low-bits"),
    Case("disagreement-fresh-greedy", 24, 17, 824855, "irregular"),
    Case("disagreement-fresh-low-bits", 24, 17, 981641, "low-bits"),
    Case("disagreement-fresh-mixed", 24, 19, 650122, "mixed"),
)


def build_circuit(case: Case) -> fq.Circuit:
    rng = Random(case.seed)
    circuit = fq.Circuit(case.qubits, dtype=torch.complex64)
    for qubit in range(case.qubits):
        circuit.h(qubit)
    if case.family == "dependent":
        for _ in range(case.depth):
            first, second = rng.sample(range(1, case.qubits), 2)
            circuit.rzz(0, first, rng.uniform(-0.65, 0.65))
            circuit.cz(0, second)
            circuit.rx(0, rng.uniform(0.12, 0.6))
        return circuit
    for layer in range(case.depth):
        if case.gradients and layer == case.depth - 1:
            circuit.ry(0, fq.Parameter("theta"))
        qubits = list(range(case.qubits))
        rng.shuffle(qubits)
        shift = rng.randrange(1, case.qubits)
        pairs = list(zip(qubits, qubits[shift:] + qubits[:shift], strict=True))
        if case.family == "low-bits":
            cutoff = case.qubits - 3
            pairs = [(a, b) for a, b in pairs if a >= cutoff or b >= cutoff]
            qubits = qubits[:8]
        elif case.family == "dense":
            pairs += [tuple(rng.sample(qubits, 2)) for _ in qubits]
        elif case.family in {"irregular", "mixed"}:
            pairs = pairs[: case.qubits // 2]
        elif case.family == "reversed":
            pairs = [(b, a) for a, b in reversed(pairs)]
        for index, (first, second) in enumerate(pairs):
            if case.family == "rotation" or (case.family == "mixed" and index % 4 == 3):
                circuit.cx(first, second)
                circuit.ry(second, rng.uniform(0.12, 0.6))
            elif index % 4 == 1:
                circuit.cz(first, second)
            else:
                circuit.rzz(first, second, rng.uniform(-0.65, 0.65))
        for qubit in qubits:
            circuit.rx(qubit, rng.uniform(0.1, 0.7))
    return circuit


def timed(replay: Callable[[], object], device: torch.device) -> float:
    torch.cuda.synchronize(device)
    started = perf_counter()
    replay()
    torch.cuda.synchronize(device)
    return 1000 * (perf_counter() - started)


def run_case(case: Case, device: torch.device, repeats: int) -> dict[str, object]:
    options = fq.ExecutionOptions(
        backend="triton", device=str(device), require_gradients=case.gradients
    )
    circuit = build_circuit(case)
    started = perf_counter()
    if case.gradients:
        plan = fq.run(circuit, options=options, inputs={"theta": 0.41}).plan
        plan_ms = None
    else:
        plan = fq.plan(circuit, options=options)
        plan_ms = 1000 * (perf_counter() - started)
    instructions = plan_program(plan).instructions
    qubits = tuple(item.wires for item in instructions)
    names = scheduling.matrix_program_gate_names(instructions)
    select = scheduling._select_matrix_schedule
    schedule_args = dict(n_qubits=case.qubits, cuda=True, gradients=case.gradients)
    greedy = select(qubits, names, **schedule_args, search=False)
    weighted = select(qubits, names, **schedule_args)
    selected = select(qubits, names, **schedule_args, device=device)
    costs = cuda_launch_costs(device, case.qubits)
    candidates = {"greedy": greedy}
    if greedy.order:
        for window, trim in (
            *((width, False) for width in scheduling._DIAGONAL_SEARCH_WINDOWS),
            (scheduling._DIAGONAL_GREEDY_WINDOW, True),
        ):
            schedule = scheduling._matrix_schedule(
                qubits, names, **schedule_args, window=window, trim_deferred=trim
            )
            if schedule not in candidates.values():
                label = f"window_{window}" + ("_trimmed" if trim else "")
                candidates[label] = schedule

    selected_name = next(key for key, item in candidates.items() if item == selected)
    weighted_name = next(key for key, item in candidates.items() if item == weighted)

    def select_weighted(*args: Any, **kwargs: Any) -> scheduling._MatrixSchedule:
        return select(*args, **{**kwargs, "device": None})

    def replay(mode: str) -> tuple[torch.Tensor, ...]:
        if mode == "auto":
            context = nullcontext()
        elif mode == "weighted":
            context = patch.object(
                scheduling, "_select_matrix_schedule", select_weighted
            )
        elif mode == "greedy":
            context = patch.object(
                scheduling, "_select_matrix_schedule", partial(select, search=False)
            )
        else:
            context = patch.object(
                scheduling, "_select_matrix_schedule", return_value=candidates[mode]
            )
        with context, torch.set_grad_enabled(case.gradients):
            if not case.gradients:
                return (fq.run(plan).statevector(),)
            angle = torch.tensor(0.41, requires_grad=True)
            state = fq.run(plan, inputs={"theta": angle}).statevector()
            (gradient,) = torch.autograd.grad(
                state[0, 1::2].abs().square().sum(), angle
            )
            return state.detach(), gradient.detach()

    modes = [*candidates, "weighted", "auto"]
    reference = replay("greedy")
    for mode in modes[1:]:
        torch.testing.assert_close(replay(mode), reference, atol=2e-5, rtol=2e-5)
    del reference

    cold: dict[str, list[float]] = {"greedy": [], "weighted": [], "auto": []}
    warm: dict[str, list[float]] = {mode: [] for mode in modes}
    rng = Random(case.seed)
    for _ in range(repeats):
        cold_order = list(cold)
        rng.shuffle(cold_order)
        for mode in cold_order:
            scheduling._search_diagonal_schedule.cache_clear()
            cold[mode].append(timed(partial(replay, mode), device))
        for mode in cold_order:
            replay(mode)
        rng.shuffle(modes)
        for mode in modes:
            warm[mode].append(timed(partial(replay, mode), device))

    warm_ms = {mode: median(values) for mode, values in warm.items()}
    cold_ms = {mode: median(values) for mode, values in cold.items()}
    fastest = min(candidates, key=lambda key: warm_ms[key])
    warm_gain = warm_ms["greedy"] - warm_ms["auto"]
    cold_extra = cold_ms["auto"] - cold_ms["greedy"]
    break_even = (
        1 + math.ceil(max(0.0, cold_extra) / warm_gain)
        if selected_name != "greedy" and warm_gain > 0
        else None
    )
    return {
        "case": case.name,
        "qubits": case.qubits,
        "depth": case.depth,
        "seed": case.seed,
        "gradients": case.gradients,
        "instructions": len(instructions),
        "plan_ms": plan_ms,
        "selected": selected_name,
        "weighted_selected": weighted_name,
        "offline_fastest": fastest,
        "calibrated_profile_available": costs is not None,
        "estimated_launch_ms": (
            None
            if costs is None or case.gradients
            else {
                mode: scheduling._calibrated_schedule_us(item, case.qubits, costs)
                / 1000
                for mode, item in candidates.items()
            }
        ),
        "estimated_scans": {mode: item.scans for mode, item in candidates.items()},
        "cold_schedule_plus_execute_ms": cold_ms,
        "warm_execute_ms": warm_ms,
        "selected_candidate_gap_pct": 100
        * (warm_ms[selected_name] / warm_ms[fastest] - 1),
        "weighted_candidate_gap_pct": 100
        * (warm_ms[weighted_name] / warm_ms[fastest] - 1),
        "auto_warm_vs_weighted_pct": 100 * (warm_ms["auto"] / warm_ms["weighted"] - 1),
        "auto_warm_regression_pct": 100 * (warm_ms["auto"] / warm_ms["greedy"] - 1),
        "break_even_executions": break_even,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--case",
        action="append",
        choices=[case.name for case in (*_CASES, *_DISAGREEMENT_CASES)],
    )
    parser.add_argument("--disagreement", action="store_true")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("--device must identify a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(device),
                "torch": torch.__version__,
                "triton": triton.__version__,
                "repeats": args.repeats,
                "cold_measurement": "schedule cache cleared with compiled kernels warmed",
            }
        ),
        flush=True,
    )
    cases = _DISAGREEMENT_CASES if args.disagreement else _CASES
    if args.case is not None:
        cases = tuple(
            case for case in (*_CASES, *_DISAGREEMENT_CASES) if case.name in args.case
        )
    for case in cases:
        print(json.dumps(run_case(case, device, args.repeats)), flush=True)


if __name__ == "__main__":
    main()
