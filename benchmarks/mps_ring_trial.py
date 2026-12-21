"""Frozen cap-paired QAOA study with three distinct cuTensorNet protocols."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

import flagquantum as fq
from benchmarks.mps_forward_parity import (
    Case,
    Gate,
    Sites,
    DRIVERS,
    STRESS,
    cycle_stop,
    gate_digest,
    run_cuquantum,
    stamp,
)
from benchmarks.mps_frozen_inputs import FIXTURE, _decode, _materialize, trial_gates
from benchmarks.mps_prefix_audit import configure
from flagquantum.simulation.mps import run_mps

DIGEST = "c33c258b19162bd7f1384d136aa3670cc4d4e00819310e2c784957e23b6251ea"
CONTROL = next(c for c in STRESS if c.family == "qaoa")
CASES = (
    CONTROL,
    *(
        Case("qaoa", n, 4, cap, seed)
        for n in (8, 10, 12)
        for seed in (8121, 8122)
        for cap in (6, 8)
    ),
)
PROTOCOLS = ("fixed", "absolute", "cycle")
METHODS = ("fq", *(p + "_" + d for d in DRIVERS for p in PROTOCOLS))
ABSOLUTE = 1e-5
REPEATS = 7


def gates_for_ring(case: Case) -> list[Gate]:
    if case == CONTROL:
        return trial_gates(case)
    records = _decode(FIXTURE.with_name("mps_ring_v1.zlib").read_bytes(), DIGEST)
    if tuple(records) != tuple(c.name for c in CASES[1:]):
        raise ValueError("Unexpected ring archive order")
    return _materialize(case, records)


def rotation(index: int, turn: int) -> tuple[str, ...]:
    offset = (index + turn) % len(METHODS)
    return METHODS[offset:] + METHODS[:offset]


@torch.no_grad()
def run_case(directory: Path, index: int) -> dict[str, Any]:
    import cuquantum
    from benchmarks.mps_sharded_forward import _rank_identity

    case = CASES[index]
    gates = gates_for_ring(case)
    stop = cycle_stop(case, gates)
    if stop != 2 * case.wires:
        raise ValueError("Expected an initial diagonal cycle")
    device = torch.device("cuda:0")
    circuit = fq.Circuit(case.wires, device=device, dtype=torch.complex64)
    operands = []
    for wires, m in gates:
        matrix = m.to(device).contiguous()
        circuit.any(*wires, matrix=matrix, name="prebuilt")
        operands.append((list(wires), matrix.reshape([2] * (2 * len(wires)))))

    def run(name: str, check: bool) -> tuple[float, Sites]:
        if name == "fq":
            start = stamp()
            state = run_mps(circuit, max_bond=case.cap, device=device, cutoff=0.0)
            elapsed = stamp() - start
            return elapsed, [x[0] for x in state.tensors] if check else []
        profile, driver = name.split("_")
        if profile == "cycle":
            t, initial = run_cuquantum(
                replace(case, cap=4), operands[:stop], driver, True
            )
            u, result = run_cuquantum(
                case, operands[stop:], driver, check, initial=initial
            )
            return t + u, result
        return run_cuquantum(
            case,
            operands,
            driver,
            check,
            abs_cutoff=ABSOLUTE if profile == "absolute" else None,
        )

    outputs = {}
    samples: dict[str, list[float]] = {m: [] for m in METHODS}
    errors = {}
    for method in METHODS:
        try:
            _, sites = run(method, True)
            outputs[method] = [x.cpu() for x in sites]
        except (RuntimeError, ValueError) as exc:
            errors[method] = str(exc)
    order = []
    for turn in range(REPEATS + 1):
        block = []
        for method in rotation(index, turn):
            if method in errors:
                continue
            block.append(method)
            try:
                ms, _ = run(method, False)
                if turn:
                    samples[method].append(ms)
            except (RuntimeError, ValueError) as exc:
                errors[method] = str(exc)
        order.append(block)
    target = directory / (case.name + ".pt")
    with target.open("xb") as f:
        torch.save(dict(gate_sha256=gate_digest(gates), outputs=outputs), f)
    return dict(
        case=case.name,
        gate_sha256=gate_digest(gates),
        snapshot_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        samples=samples,
        order=order,
        errors=errors,
        abs_cutoff=ABSOLUTE,
        cycle_stop=stop,
        cuquantum=cuquantum.__version__,
        **_rank_identity(device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    configure()
    args.directory.mkdir(exist_ok=False, parents=True)
    with (args.directory / "rows.jsonl").open("x", encoding="utf-8") as stream:
        for index, case in enumerate(CASES):
            row = run_case(args.directory, index)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(case.name, row["errors"], flush=True)


if __name__ == "__main__":
    main()
