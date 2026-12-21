"""Interleaved static-topology CUDA graph trials against guarded and cuQuantum MPS."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any

import torch

import flagquantum as fq
from benchmarks.mps_forward_parity import DRIVERS, gate_digest, run_cuquantum, stamp
from benchmarks.mps_frozen_inputs import trial_gates
from benchmarks.mps_prefix_audit import configure
from benchmarks.mps_roundoff import GRID, PAIRS
from benchmarks.mps_sharded_forward import _rank_identity
from benchmarks.mps_small_bonds import REPEATS
from flagquantum.simulation.mps.dual_graph import DualGraph
from flagquantum.simulation.mps.precision_guard import run_guarded_mps

METHODS = ("graph", "guard", *DRIVERS)


@torch.no_grad()
def measure(folder, source, case, *, skip_rejected: bool = False) -> dict[str, Any]:
    import cuquantum

    device = torch.device("cuda:0")
    gates = trial_gates(source)
    circuit = fq.Circuit(case.wires, device=device, dtype=torch.complex128)
    operands = []
    for w, m in gates:
        op = m.to(device=device, dtype=torch.complex128).contiguous()
        operands.append((list(w), op.reshape([2] * 2 * len(w))))
        circuit.any(*w, matrix=op, name="prebuilt")
    errors = {}
    outputs = {}
    samples = {k: [] for k in METHODS}
    reports = {"graph": [], "guard": []}
    build = None
    baseline = torch.cuda.memory_allocated()
    try:
        t = stamp()
        graph = DualGraph(circuit, case.cap, skip_rejected=skip_rejected)
        build = stamp() - t
    except (RuntimeError, ValueError) as exc:
        errors["graph"] = str(exc)
    allocated = torch.cuda.memory_allocated() - baseline
    for turn in range(-1, REPEATS + 1):
        off = max(turn, 0) % len(METHODS)
        for method in METHODS[off:] + METHODS[:off]:
            if method in errors:
                continue
            try:
                if method in reports:
                    start = stamp()
                    state, r = (
                        graph(circuit)
                        if method == "graph"
                        else run_guarded_mps(circuit, case.cap, framed=True)
                    )
                    elapsed = stamp() - start
                    reports[method].append(vars(r))
                    if turn < 0:
                        outputs[method] = [x[0].cpu() for x in state.tensors]
                    del state
                else:
                    elapsed, out = run_cuquantum(
                        case, operands, method, turn < 0, double=True
                    )
                    if turn < 0:
                        outputs[method] = [x.cpu() for x in out]
                if turn > 0:
                    samples[method].append(elapsed)
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                errors[method] = str(exc)
    path = folder / (case.name + ".pt")
    digest = gate_digest(gates)
    torch.save(dict(case=case.name, digest=digest, outputs=outputs), path)
    return dict(
        case=case.name,
        digest=digest,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        samples=samples,
        reports=reports,
        errors=errors,
        build_ms=build,
        skip_rejected=skip_rejected,
        allocated=allocated,
        cuquantum=str(cuquantum.__version__),
        **_rank_identity(device),
    )


def capture(folder: Path, *, skip_rejected: bool = False) -> None:
    configure()
    os.environ.update(FQ_MPS_PRODUCT_SWAP_RANK="1", FQ_TRITON_MPS_JACOBI_DOUBLE="1")
    folder.mkdir()
    with (folder / "rows.jsonl").open("x") as f:
        for source, case in PAIRS + GRID:
            row = measure(folder, source, case, skip_rejected=skip_rejected)
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            print(case.name, row["errors"], row["reports"]["graph"][:1], flush=True)


def _graph_reason(r):
    from benchmarks.mps_small_bonds_audit import require

    f, n, bad = r["infidelity"], r["norm_delta"], r["invalid"]
    require(type(bad) is int and bad >= 0, "invalid splits")
    if f is None or n is None:
        require(f is n is None and r["reason"] == "invalid", "invalid metrics")
    else:
        require(
            all(type(v) is float and 0 <= v < math.inf for v in (f, n)),
            "graph metrics",
        )
        reason = (
            "invalid"
            if bad
            else "disagreement" if f > 2.5e-6 or n > 2.5e-5 else "accepted"
        )
        require(r["reason"] == reason, "graph path")
    return r["reason"]


def _graph_report(reports, *, skip_rejected: bool = False, warmups: int = 2):
    from benchmarks.mps_small_bonds_audit import require

    require(len(reports) == REPEATS + warmups, "graph coverage")
    for index, r in enumerate(reports):
        f, n, bad = r["infidelity"], r["norm_delta"], r["invalid"]
        require(type(bad) is int and bad >= 0, "invalid splits")
        if skip_rejected and index and reports[0]["reason"] != "accepted":
            require(
                r["reason"] == "prior_rejection" and bad == 0 and f is n is None,
                "rejection bypass",
            )
            continue
        _graph_reason(r)
        require(r["reason"] == reports[0]["reason"], "unstable replay")
    return reports[0]["reason"]


def audit(
    folder: Path, *, reference=None, skip_rejected: bool = False
) -> dict[str, Any]:
    from benchmarks.mps_balanced_reference import checked_sites
    from benchmarks.mps_forward_parity import (
        FIDELITY_TOL,
        NORM_TOL,
        dense,
        fidelity,
        inner,
        qualifies,
    )
    from benchmarks.mps_layer_parity import reference as random_ref
    from benchmarks.mps_ring_audit import metric
    from benchmarks.mps_roundoff import guard_route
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
        all(env.values()) and env["device_model"].startswith("NVIDIA A800"),
        "environment",
    )
    rows = []
    for (source, case), data in zip(PAIRS + GRID, raw, strict=True):
        gates = trial_gates(source)
        digest = gate_digest(gates)
        require(
            all(data[k] == v for k, v in env.items())
            and data["case"] == case.name
            and data["digest"] == digest,
            "identity",
        )
        blob = (folder / (case.name + ".pt")).read_bytes()
        require(hashlib.sha256(blob).hexdigest() == data["sha256"], "snapshot hash")
        record = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
        require(
            record["case"] == case.name and record["digest"] == digest,
            "snapshot identity",
        )
        row = dict(case=case.name, errors=data["errors"], passed=False, speedup=None)
        rows.append(row)
        if data["errors"]:
            continue
        sites = record["outputs"]
        require(set(sites) == set(data["samples"]) == set(METHODS), "methods")
        times = {k: latency(samples) for k, samples in data["samples"].items()}
        build = data["build_ms"]
        require(type(build) is float and 0 < build < math.inf, "build time")
        require(data.get("skip_rejected", False) is skip_rejected, "rejection policy")
        reason = _graph_report(data["reports"]["graph"], skip_rejected=skip_rejected)
        guard_route(data["reports"]["guard"], gates, framed=True, wires=case.wires)
        if reason != "accepted":
            require(
                len(sites["graph"]) == len(sites["guard"])
                and all(
                    torch.equal(a, b)
                    for a, b in zip(sites["graph"], sites["guard"], strict=True)
                ),
                "fallback snapshot",
            )
        if reference is not None:
            ref = reference(case, gates)
        elif (source, case) in PAIRS:
            ref = random_ref(case, gates)[0]
        else:
            ref = checked_sites(case, gates)
        if ref is None:
            row["errors"] = {"reference": "unresolved"}
            continue
        ideal = dense(case.wires, gates)
        metrics = {
            k: metric(case, x, ref, ideal, dtype=torch.complex128)
            for k, x in sites.items()
        }
        for k, x in sites.items():
            metrics[k]["strict"] = fidelity(x, sites["gesvd"])
        passed = [
            k
            for k, v in metrics.items()
            if abs(1 - v["capped"]) <= FIDELITY_TOL and v["norm_delta"] <= NORM_TOL
        ]
        valid = [
            k
            for k in METHODS
            if qualifies(metrics, k, case, capped_norm2=inner(ref, ref).real)
        ]
        best = min(
            (k for k in DRIVERS if k in valid), key=times.__getitem__, default=None
        )
        speed = times[best] / times["graph"] if best and "graph" in valid else None
        saving = times["guard"] - times["graph"]
        row.update(
            reason=reason,
            medians_ms=times,
            build_ms=build,
            metrics=metrics,
            independent=passed,
            passed="graph" in passed,
            qualified=valid,
            best=best,
            speedup=speed,
            guard_ratio=times["guard"] / times["graph"],
            break_even=math.ceil(build / saving) if saving > 0 else None,
        )
    speed = (
        statistics.geometric_mean(r["speedup"] for r in rows)
        if all(r["speedup"] is not None for r in rows)
        else None
    )
    return dict(
        environment=env, rows=rows, strict_speedup=speed, release_gate_allowed=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--skip-rejected", action="store_true")
    args = parser.parse_args()
    if args.audit:
        torch.set_num_threads(1)
        result = audit(args.folder, skip_rejected=args.skip_rejected)
        print(json.dumps(result, allow_nan=False, indent=2))
        if (result["strict_speedup"] or 0) < 1.5:
            raise SystemExit(1)
    else:
        capture(args.folder, skip_rejected=args.skip_rejected)
