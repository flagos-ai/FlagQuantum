"""Measure the host precision retry including all prefix and suffix work."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch

from benchmarks.mps_forward_parity import gate_digest
from benchmarks.mps_frozen_inputs import trial_gates
from benchmarks.mps_layer_parity import PAIRS
from benchmarks.mps_prefix_audit import configure
from benchmarks.mps_small_bonds import PAIRS as GRID
from flagquantum.simulation.mps.precision_prefix import run_precision_prefix

CASES = PAIRS + GRID[:7]


@torch.no_grad()
def capture(folder: Path, device: torch.device, *, controls: bool = False) -> None:
    configure()
    os.environ["FQ_TRITON_MPS_JACOBI_DOUBLE"] = "1"
    folder.mkdir()
    for source, case in (GRID[7:] if controls else CASES):
        gates = trial_gates(source)
        inputs = [(w, m.to(device=device, dtype=torch.complex128)) for w, m in gates]
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            state, end, digits = run_precision_prefix(
                case.wires, inputs, case.cap, device=device
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            row = dict(
                case=case.name,
                gate_sha256=gate_digest(gates),
                digits=digits,
                end=end,
                seconds=elapsed,
                swaps=state.local_swap_count,
                grouped=state.grouped_swap_count,
                device=str(device),
                sites=[t[0].cpu() for t in state.tensors],
            )
            print(case.name, end, digits, elapsed, flush=True)
        except (RuntimeError, ValueError) as exc:
            row = dict(case=case.name, gate_sha256=gate_digest(gates), error=str(exc))
            print(case.name, exc, flush=True)
        torch.save(row, folder / (case.name + ".pt"))


def audit(folder: Path, *, controls: bool = False) -> dict[str, Any]:
    from benchmarks.mps_balanced_reference import checked_sites
    from benchmarks.mps_forward_parity import FIDELITY_TOL, NORM_TOL, dense
    from benchmarks.mps_layer_parity import reference
    from benchmarks.mps_ring_audit import metric
    from benchmarks.mps_small_bonds_audit import require

    rows = []
    devices = set()
    for source, case in (GRID[7:] if controls else CASES):
        gates = trial_gates(source)
        data = torch.load(
            folder / (case.name + ".pt"), map_location="cpu", weights_only=True
        )
        require(
            data["case"] == case.name and data["gate_sha256"] == gate_digest(gates),
            "identity",
        )
        row: dict[str, Any] = dict(case=case.name, passed=False)
        rows.append(row)
        if "error" in data:
            row["error"] = data["error"]
            continue
        devices.add(data["device"])
        boundaries = [
            i
            for i in range(1, len(gates))
            if len(gates[i - 1][0]) == 2 and len(gates[i][0]) == 1
        ]
        boundaries.extend([len(gates)] * 3)
        swaps = sum(2 * (abs(w[0] - w[1]) - 1) for w, _ in gates if len(w) == 2)
        require(
            data["end"] in boundaries[1:3]
            and data["digits"]
            in (
                (96,)
                if data["end"] == boundaries[1] != boundaries[2]
                else (96, 192, 384, 768, 1536)
            )
            and data["swaps"] == swaps
            and 0 <= data["grouped"] <= swaps
            and type(data["seconds"]) is float
            and 0 < data["seconds"] < math.inf,
            "prefix",
        )
        row.update(
            {
                k: data[k]
                for k in ("end", "digits", "seconds", "swaps", "grouped", "device")
            }
        )
        if (source, case) in PAIRS:
            ref, level = reference(case, gates)
            row["reference_digits"] = level
            if ref is None:
                row["error"] = "Reference did not converge"
                continue
        else:
            ref = checked_sites(case, gates)
        stats = metric(
            case, data["sites"], ref, dense(case.wires, gates), dtype=torch.complex128
        )
        row.update(stats)
        row["passed"] = (
            abs(1 - stats["capped"]) <= FIDELITY_TOL and stats["norm_delta"] <= NORM_TOL
        )
    require(len(devices) <= 1, "mixed devices")
    return dict(
        rows=rows, passed=all(r["passed"] for r in rows), release_gate_allowed=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    if args.audit:
        torch.set_num_threads(1)
        result = audit(args.directory, controls=args.controls)
        print(json.dumps(result, indent=2, allow_nan=False))
        if not result["passed"]:
            raise SystemExit(1)
    else:
        capture(args.directory, torch.device(args.device), controls=args.controls)
