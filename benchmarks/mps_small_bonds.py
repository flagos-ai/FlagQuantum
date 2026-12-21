"""Interleaved A800 validation for deferred reports across small MPS caps."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

import flagquantum as fq
from benchmarks.mps_forward_parity import (
    DRIVERS,
    STRESS,
    SWEEP_CASES,
    Case,
    Sites,
    gate_digest,
    run_cuquantum,
    stamp,
)
from benchmarks.mps_frozen_inputs import trial_gates
from benchmarks.mps_prefix_audit import configure
from benchmarks.mps_sharded_forward import _rank_identity
from flagquantum.simulation.mps import run_mps

SOURCES = (*STRESS[-3:], SWEEP_CASES[2])
PAIRS = tuple(
    (source, replace(source, cap=cap)) for source in SOURCES for cap in range(2, 9)
)
ORDER = ("previous", "auto", "auto", "previous")
REPEATS = 7


def select_previous(previous: bool, cap: int) -> None:
    """Reproduce the cap policy before extending automatic report grouping."""
    for key in ("FQ_MPS_GROUP_ADJACENT_REPORTS", "FQ_MPS_GROUP_SWAP_REPORTS"):
        if previous and cap not in (6, 8):
            os.environ[key] = "0"
        else:
            os.environ.pop(key, None)


@torch.no_grad()
def measure(directory: Path, source: Case, case: Case) -> dict[str, Any]:
    import cuquantum

    device = torch.device("cuda:0")
    gates = trial_gates(source)
    circuit = fq.Circuit(case.wires, device=device, dtype=torch.complex64)
    operands = []
    for wires, matrix in gates:
        gate = matrix.to(device).contiguous()
        circuit.any(*wires, matrix=gate, name="prebuilt")
        operands.append((list(wires), gate.reshape([2] * (2 * len(wires)))))
    digest = gate_digest(gates)
    outputs: dict[str, Sites] = {}
    records = {}
    blocks = []
    samples: dict[str, list[float]] = {key: [] for key in DRIVERS}
    errors = {}

    def forward() -> Any:
        return run_mps(circuit, max_bond=case.cap, device=device, cutoff=0.0)

    for index, mode in enumerate(ORDER):
        select_previous(mode == "previous", case.cap)
        state = forward()
        key = str(index)
        outputs[key] = [x[0].cpu() for x in state.tensors]
        records[key] = [r.summary() for r in state.truncation_records]
        times = []
        forward()
        for _ in range(REPEATS):
            start = stamp()
            result = forward()
            times.append(stamp() - start)
            del result
        blocks.append(
            dict(
                mode=mode,
                samples=times,
                swaps=state.local_swap_count,
                grouped_swaps=state.grouped_swap_count,
                grouped_adjacent=state.grouped_adjacent_count,
            )
        )
        if index == 1:
            for driver in DRIVERS:
                try:
                    _, out = run_cuquantum(case, operands, driver, True)
                    outputs[driver] = [x.cpu() for x in out]
                except (ValueError, RuntimeError) as exc:
                    errors[driver] = str(exc)
            for turn in range(REPEATS + 1):
                offset = turn % len(DRIVERS)
                for driver in DRIVERS[offset:] + DRIVERS[:offset]:
                    if driver in errors:
                        continue
                    try:
                        t, _ = run_cuquantum(case, operands, driver, False)
                        if turn:
                            samples[driver].append(t)
                    except (ValueError, RuntimeError) as exc:
                        errors[driver] = str(exc)
    target = directory / (case.name + ".pt")
    with target.open("xb") as f:
        torch.save(
            dict(outputs=outputs, records=records, case=case.name, gate_sha256=digest),
            f,
        )
    return dict(
        case=case.name,
        gate_sha256=digest,
        blocks=blocks,
        cuq_samples=samples,
        errors=errors,
        snapshot_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        cuquantum=cuquantum.__version__,
        **_rank_identity(device),
    )


@torch.no_grad()
def measure_double(
    directory: Path,
    source: Case,
    case: Case,
    *,
    roundoff: bool = False,
    product: bool = False,
    guarded: bool = False,
    framed: bool = False,
) -> dict[str, Any]:
    """Time matched complex128 storage, using the frozen complex64 gate values."""
    import cuquantum

    device = torch.device("cuda:0")
    gates = trial_gates(source)
    circuit = fq.Circuit(case.wires, device=device, dtype=torch.complex128)
    operands = []
    for wires, matrix in gates:
        gate = matrix.to(device=device, dtype=torch.complex128).contiguous()
        circuit.any(*wires, matrix=gate, name="prebuilt")
        operands.append((list(wires), gate.reshape([2] * (2 * len(wires)))))
    if guarded:
        from flagquantum.simulation.mps.precision_guard import run_guarded_mps

        if not product:
            raise ValueError("Guarded trials require the product policy")
    probes = []
    local_swaps = None
    if product and roundoff:
        raise ValueError("Product rank requires zero numerical cutoff")
    os.environ["FQ_TRITON_MPS_JACOBI_DOUBLE"] = (
        "roundoff" if roundoff else "1" if product else "auto"
    )
    os.environ["FQ_MPS_PRODUCT_SWAP_RANK"] = "1" if product else "0"
    outputs: dict[str, Sites] = {}
    methods = ("fq", *DRIVERS)
    samples: dict[str, list[float]] = {key: [] for key in methods}
    errors = {}
    counts = {}
    layer = os.getenv("FQ_MPS_DOUBLE_LAYER") == "1"
    for turn in range(-1, REPEATS + 1):
        offset = max(turn, 0) % len(methods)
        for method in methods[offset:] + methods[:offset]:
            if method in errors:
                continue
            try:
                if method == "fq":
                    start = stamp()
                    if guarded:
                        state, probe = run_guarded_mps(circuit, case.cap, framed=framed)
                    else:
                        state = run_mps(
                            circuit, max_bond=case.cap, device=device, cutoff=0.0
                        )
                    elapsed = stamp() - start
                    if guarded:
                        probes.append(vars(probe))
                    if turn < 0:
                        outputs[method] = [x[0].cpu() for x in state.tensors]
                        local_swaps = state.local_swap_count
                        counts = dict(
                            swaps=state.grouped_swap_count,
                            adjacent=state.grouped_adjacent_count,
                            cycles=state.cycle_rank_count,
                        )
                        if product:
                            counts["product"] = state.product_rank_count
                    del state
                else:
                    elapsed, out = run_cuquantum(
                        case, operands, method, turn < 0, double=True
                    )
                    if turn < 0:
                        outputs[method] = [x.cpu() for x in out]
                if turn > 0:
                    samples[method].append(elapsed)
            except (ValueError, RuntimeError) as exc:
                errors[method] = str(exc)
    target = directory / (case.name + ".pt")
    digest = gate_digest(gates)
    with target.open("xb") as f:
        torch.save(dict(outputs=outputs, case=case.name, gate_sha256=digest), f)
    return dict(
        case=case.name,
        gate_sha256=digest,
        dtype="complex128",
        counts=counts,
        layer=layer,
        roundoff=roundoff,
        product=product,
        probes=probes,
        framed=framed,
        local_swaps=local_swaps,
        samples=samples,
        errors=errors,
        snapshot_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        cuquantum=cuquantum.__version__,
        **_rank_identity(device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--double", action="store_true")
    parser.add_argument("--layer", action="store_true")
    args = parser.parse_args()
    if args.layer and not args.double:
        parser.error("--layer requires --double")
    configure()
    if args.layer:
        os.environ["FQ_MPS_DOUBLE_LAYER"] = "1"
    args.directory.mkdir(parents=True, exist_ok=False)
    with (args.directory / "rows.jsonl").open("x", encoding="utf-8") as stream:
        for source, case in PAIRS:
            row = (measure_double if args.double else measure)(
                args.directory, source, case
            )
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(case.name, row["errors"], flush=True)


if __name__ == "__main__":
    main()
