"""Reapply each first failing gate to two saved MPSs locally, outside timing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from benchmarks.mps_balanced_reference import capped_sites
from benchmarks.mps_forward_parity import DRIVERS
from benchmarks.mps_frozen_inputs import trial_gates
from benchmarks.mps_prefix_audit import measure
from benchmarks.mps_prefix_diagnostics import CASES, audit, precisions


def local_replay(folder: Path, refs: Path) -> list[dict[str, Any]]:
    """Compare a reference input with the observed input, keeping their gauges.

    Each input is the saved complex128 MPS before the failing gate. Apply
    that gate, including its routing, with independent host SVDs. Rounding
    the reference before restarting is itself part of this experiment.
    """
    summary = audit(folder, refs)
    rows = []
    for source, case in CASES:
        gates = trial_gates(source)
        ref = torch.load(
            refs / (case.name + f"-{precisions(case)[1]}.pt"),
            map_location="cpu",
            weights_only=True,
        )["sites"]
        raw = torch.load(
            folder / (case.name + ".pt"), map_location="cpu", weights_only=True
        )["outputs"]
        for driver in DRIVERS:
            result = summary["cases"][case.name][driver]
            if result["missing"]:
                raise ValueError("Incomplete prefix sweep")
            i = result["first"]
            if i is None:
                continue
            if i < 2:
                raise ValueError("No preceding state")
            row: dict[str, Any] = dict(
                name=case.name, driver=driver, index=i, wires=list(gates[i - 1][0])
            )
            for mode, sites in (
                ("reference", ref[i - 1]),
                ("observed", raw[i - 1][driver]),
            ):
                a, b = [
                    capped_sites(case, [gates[i - 1]], digits=d, initial=sites)
                    for d in (50, 90)
                ]
                convergence = measure(a, b)
                if not (
                    abs(1 - convergence["fidelity"]) <= 1e-9
                    and abs(convergence["norm2_delta"]) <= 1e-8
                ):
                    row[mode] = dict(error="Single gate did not converge")
                    continue
                row[mode] = measure(b, ref[i])
                if mode == "observed":
                    row["replay_vs_original"] = measure(b, raw[i][driver])
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("refs", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(local_replay(args.folder, args.refs), allow_nan=False))
