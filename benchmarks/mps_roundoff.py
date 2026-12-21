"""Compare numerical suppression and structural SWAP bounds in separate trials."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import statistics
from pathlib import Path
from typing import Any

import torch

from benchmarks.mps_forward_parity import Gate
from benchmarks.mps_layer_parity import PAIRS, reference
from benchmarks.mps_prefix_audit import configure
from benchmarks.mps_small_bonds import PAIRS as GRID, measure_double


def capture(folder: Path, *, product: bool = False) -> None:
    configure()
    folder.mkdir()
    with (folder / "rows.jsonl").open("x") as stream:
        for source, case in PAIRS + GRID:
            row = measure_double(
                folder, source, case, roundoff=not product, product=product
            )
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(case.name, row["errors"], flush=True)


def product_count(n: int, cap: int, gates: list[Gate]) -> int:
    """Replay logical labels independently of physical tensor storage."""
    widths = [1] * (n + 1)
    labels = list(range(n))
    used: set[int] = set()
    reductions = 0

    def split(i: int, swap: bool) -> None:
        nonlocal reductions
        a, b = labels[i : i + 2]
        l, k, r = widths[i : i + 3]
        full = min(cap, 2 * l, 2 * r)
        rank = full
        if swap:
            labels[i : i + 2] = [b, a]
            if a not in used:
                rank = min(rank, r)
            if b not in used:
                rank = min(rank, l)
            if a not in used and b not in used:
                rank = min(rank, k)
        else:
            used.update((a, b))
        reductions += int(rank < full)
        widths[i + 1] = rank

    for wires, _ in gates:
        if len(wires) == 1:
            continue
        lo, hi = sorted(wires)
        mid = (lo + hi) // 2
        route = [*range(lo, mid), *range(hi - 1, mid, -1)]
        for bond in route:
            split(bond, True)
        split(mid, False)
        for bond in reversed(route):
            split(bond, True)
    return reductions


def audit(folder: Path, *, product: bool = False) -> dict[str, Any]:
    from benchmarks.mps_balanced_reference import checked_sites
    from benchmarks.mps_forward_parity import (
        DRIVERS,
        FIDELITY_TOL,
        NORM_TOL,
        dense,
        fidelity,
        inner,
        qualifies,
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
            and row["roundoff"] is (not product)
            and row.get("product", False) is product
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
        if product:
            expected = (
                product_count(case.wires, case.cap, gates)
                if case.family == "random"
                else 0
            )
            require(
                type(row["counts"]["product"]) is int
                and row["counts"]["product"] == expected,
                "product rank",
            )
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
        if product:
            for key, output in data["outputs"].items():
                metrics[key]["strict"] = fidelity(output, data["outputs"]["gesvd"])
            valid = [
                k
                for k in ("fq", *DRIVERS)
                if qualifies(metrics, k, case, capped_norm2=inner(ref, ref).real)
            ]
            times = result["medians_ms"]
            best = min(
                (k for k in DRIVERS if k in valid), key=times.__getitem__, default=None
            )
            result.update(
                qualified=valid,
                best=best,
                speedup=times[best] / times["fq"] if best and "fq" in valid else None,
            )
    complete = product and all(r.get("speedup") is not None for r in rows)
    speed = statistics.geometric_mean(r["speedup"] for r in rows) if complete else None
    return dict(
        environment=env,
        rows=rows,
        passed=all(r["passed"] for r in rows)
        and (not product or (speed is not None and speed >= 1.5)),
        fq_relative_floor=None if product else 1e-14,
        strict_speedup=speed,
        release_gate_allowed=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--product", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        torch.set_num_threads(1)
        report = audit(args.folder, product=args.product)
        print(json.dumps(report, allow_nan=False, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
    else:
        capture(args.folder, product=args.product)
