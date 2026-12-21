"""Additional frozen random circuits for double-precision layer switching."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

import flagquantum as fq
from benchmarks.mps_balanced_reference import capped_sites
from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    NORM_TOL,
    ROUTING_CASES,
    Case,
    Gate,
    Sites,
    fidelity,
    inner,
    dense,
    gate_digest,
)
from benchmarks.mps_frozen_inputs import trial_gates
from benchmarks.mps_prefix_audit import configure
from flagquantum.simulation.mps import run_mps

PAIRS = tuple((s, replace(s, cap=3 + 2 * (s.seed - 933))) for s in ROUTING_CASES)


@torch.no_grad()
def capture(folder: Path) -> None:
    configure()
    os.environ["FQ_TRITON_MPS_JACOBI_DOUBLE"] = "auto"
    device = torch.device("cuda:0")
    folder.mkdir()
    for source, case in PAIRS:
        gates = trial_gates(source)
        circuit = fq.Circuit(case.wires, device=device, dtype=torch.complex128)
        for w, m in gates:
            circuit.any(*w, matrix=m.cdouble().to(device), name="prebuilt")
        out: dict[str, Any] = {"digest": gate_digest(gates)}
        for opt in ("0", "1"):
            os.environ["FQ_MPS_DOUBLE_LAYER"] = opt
            state = run_mps(circuit, max_bond=case.cap, device=device, cutoff=0.0)
            out[opt] = [x[0].cpu() for x in state.tensors]
            out["groups" + opt] = state.grouped_swap_count
        torch.save(out, folder / (case.name + ".pt"))


def reference(case: Case, gates: list[Gate]) -> tuple[Sites | None, int]:
    """Increase precision using only disagreement between independent runs."""
    for low, high in ((50, 90), (130, 180), (260, 360), (520, 720), (900, 1100)):
        a = capped_sites(case, gates, digits=low)
        b = capped_sites(case, gates, digits=high)
        if (
            abs(inner(a, a).real - inner(b, b).real) <= 1e-8
            and abs(1 - fidelity(a, b)) <= 1e-9
        ):
            return b, high
    return None, 1100


def audit(folder: Path) -> dict[str, Any]:
    from benchmarks.mps_ring_audit import metric
    from benchmarks.mps_small_bonds_audit import layer_swaps, require

    rows = []
    for source, case in PAIRS:
        gates = trial_gates(source)
        data = torch.load(
            folder / (case.name + ".pt"), weights_only=True, map_location="cpu"
        )
        require(
            data["digest"] == gate_digest(gates) and data["groups0"] == 0, "baseline"
        )
        if case.wires % 2:
            require(data["groups1"] == 0, "odd width")
        else:
            layer_swaps(case, gates, data["groups1"])
        row: dict[str, Any] = dict(
            case=case.name, grouped=data["groups1"], passed=False
        )
        rows.append(row)
        ref, digits = reference(case, gates)
        row["digits"] = digits
        if ref is None:
            row["error"] = "Independent capped reference failed precision convergence"
            continue
        ideal = dense(case.wires, gates)
        for key, label in (("0", "previous"), ("1", "layer")):
            values = metric(case, data[key], ref, ideal, dtype=torch.complex128)
            row[label] = dict(
                **values,
                passed=abs(values["capped"] - 1) <= FIDELITY_TOL
                and values["norm_delta"] <= NORM_TOL,
            )
        row["passed"] = row["layer"]["passed"]
    return dict(
        rows=rows, passed=all(r["passed"] for r in rows), release_gate_allowed=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.audit:
        report = audit(args.folder)
        print(json.dumps(report, indent=2, allow_nan=False))
        if not report["passed"]:
            raise SystemExit(1)
    else:
        capture(args.folder)
