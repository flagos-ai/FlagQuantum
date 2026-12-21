"""Diagnostic relative roundoff suppression. Never score as zero-cutoff speedup."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import torch

from benchmarks.mps_layer_parity import PAIRS, reference
from benchmarks.mps_prefix_audit import configure
from benchmarks.mps_small_bonds import PAIRS as GRID, measure_double


def capture(folder: Path) -> None:
    configure()
    folder.mkdir()
    with (folder / "rows.jsonl").open("x") as stream:
        for source, case in PAIRS + GRID:
            row = measure_double(folder, source, case, roundoff=True)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(case.name, row["errors"], flush=True)


def audit(folder: Path) -> dict[str, Any]:
    from benchmarks.mps_balanced_reference import checked_sites
    from benchmarks.mps_forward_parity import (
        DRIVERS,
        FIDELITY_TOL,
        NORM_TOL,
        dense,
        gate_digest,
    )
    from benchmarks.mps_frozen_inputs import trial_gates
    from benchmarks.mps_ring_audit import metric
    from benchmarks.mps_small_bonds_audit import latency, require

    raw = [
        json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()
    ]
    require(len(raw) == len(PAIRS + GRID), "coverage")
    env = {
        k: raw[0][k]
        for k in (
            "host_token",
            "device_token",
            "device_model",
            "torch_version",
            "cuquantum",
        )
    }
    require(
        all(env.values()) and env["device_model"].startswith("NVIDIA A800"), "device"
    )
    rows = []
    for (source, case), row in zip(PAIRS + GRID, raw, strict=True):
        gates = trial_gates(source)
        digest = gate_digest(gates)
        require(
            row["case"] == case.name
            and row["gate_sha256"] == digest
            and row["roundoff"] is True
            and row["layer"] is False
            and row["dtype"] == "complex128"
            and all(row[k] == v for k, v in env.items()),
            "identity",
        )
        blob = (folder / (case.name + ".pt")).read_bytes()
        require(hashlib.sha256(blob).hexdigest() == row["snapshot_sha256"], "hash")
        data = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        require(data["case"] == case.name and data["gate_sha256"] == digest, "snapshot")
        methods = {"fq", *DRIVERS}
        require(
            not row["errors"]
            and set(data["outputs"]) == set(row["samples"]) == methods,
            "methods",
        )
        if case.family == "random":
            lengths = [
                abs(w[0] - w[1]) - 1
                for w, _ in gates
                if len(w) == 2 and abs(w[0] - w[1]) >= 3
            ]
            count = row["counts"]["swaps"]
            require(type(count) is int and 0 < count <= 2 * sum(lengths), "swaps")
        result: dict[str, Any] = dict(
            case=case.name,
            passed=False,
            medians_ms={k: latency(v) for k, v in row["samples"].items()},
        )
        rows.append(result)
        if (source, case) in PAIRS:
            ref, digits = reference(case, gates)
            result["digits"] = digits
            if ref is None:
                result["error"] = "Reference did not converge"
                continue
        else:
            ref = checked_sites(case, gates)
        ideal = dense(case.wires, gates)
        metrics = {
            k: metric(case, x, ref, ideal, dtype=torch.complex128)
            for k, x in data["outputs"].items()
        }
        result["metrics"] = metrics
        result["independent_pass"] = [
            k
            for k, v in metrics.items()
            if abs(1 - v["capped"]) <= FIDELITY_TOL and v["norm_delta"] <= NORM_TOL
        ]
        result["passed"] = "fq" in result["independent_pass"]
    return dict(
        environment=env,
        rows=rows,
        passed=all(r["passed"] for r in rows),
        fq_relative_floor=1e-14,
        strict_speedup=None,
        release_gate_allowed=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        torch.set_num_threads(1)
        report = audit(args.folder)
        print(json.dumps(report, allow_nan=False, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
    else:
        capture(args.folder)
