"""Compare numerical suppression and structural SWAP bounds in separate trials."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import statistics
from pathlib import Path
from typing import Any

import torch

from benchmarks.mps_forward_parity import Gate
from benchmarks.mps_layer_parity import PAIRS, reference
from benchmarks.mps_prefix_audit import configure
from benchmarks.mps_small_bonds import PAIRS as GRID
from benchmarks.mps_small_bonds import measure_double


def capture(
    folder: Path, *, product: bool = False, guarded: bool = False, framed: bool = False
) -> None:
    configure()
    folder.mkdir()
    with (folder / "rows.jsonl").open("x") as stream:
        for source, case in PAIRS + GRID:
            row = measure_double(
                folder,
                source,
                case,
                roundoff=not product,
                product=product,
                guarded=guarded,
                framed=framed,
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
        left_dim, k, r = widths[i : i + 3]
        full = min(cap, 2 * left_dim, 2 * r)
        rank = full
        if swap:
            labels[i : i + 2] = [b, a]
            if a not in used:
                rank = min(rank, r)
            if b not in used:
                rank = min(rank, left_dim)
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


def guard_route(
    probes: list[dict[str, Any]],
    gates: list[Gate],
    *,
    framed: bool = False,
    wires: int | None = None,
    warmups: int = 2,
    routed: bool = False,
) -> int:
    """Replay the decision for validation, warmup and every timed sample."""
    from benchmarks.mps_small_bonds import REPEATS
    from benchmarks.mps_small_bonds_audit import require

    require(len(probes) == REPEATS + warmups, "probe coverage")
    ends = [
        i
        for i in range(1, len(gates))
        if len(gates[i - 1][0]) == 2 and len(gates[i][0]) == 1
    ]
    ends.extend([len(gates)] * 3)
    for probe in probes:
        errors = (probe["infidelity"], probe["norm_delta"])
        require(
            all(type(e) is float and math.isfinite(e) and e >= 0 for e in errors),
            "probe values",
        )
        retry = errors[0] > 2.5e-6 or errors[1] > 2.5e-5
        basis = probe.get("basis", "")
        second = (probe.get("candidate_infidelity"), probe.get("candidate_norm_delta"))
        if retry and framed:
            require(
                basis in ("parity", "schmidt") and basis == probes[0]["basis"], "basis"
            )
            require(
                all(type(e) is float and math.isfinite(e) and e >= 0 for e in second),
                "candidate probe",
            )
            retry = second[0] > 2.5e-6 or second[1] > 2.5e-5
        else:
            require(
                basis == "" and second == (None, None) and not probes[0].get("basis"),
                "unexpected candidate",
            )
        end, digits = probe["prefix"], probe["digits"]
        require(type(end) is int and type(digits) is int, "retry fields")
        accepted = False
        cut = probe.get("route_cut", "")
        require(
            cut in ("", "left", "center") and cut == probes[0].get("route_cut", ""),
            "route cut",
        )
        if cut:
            require(
                routed and wires is not None and retry and basis == "schmidt",
                "unexpected route cut",
            )
        if wires is not None or "checkpoint" in probe:
            checkpoint = probe["checkpoint"]
            agreed = probe["checkpoint_agreed"]
            values = (probe["checkpoint_infidelity"], probe["checkpoint_norm_delta"])
            require(
                type(checkpoint) is int and type(agreed) is bool, "checkpoint fields"
            )
            expected = 0
            if retry and basis == "schmidt":
                require(wires is not None, "checkpoint wires")
                for index in range(ends[0], ends[1] - 1):
                    pair = gates[index][0]
                    if len(pair) == 2 and 2 * abs(pair[0] - pair[1]) >= wires:
                        expected = index + 1
                        break
            if cut:
                require(cut == ("left" if expected else "center"), "cut position")
                expected = expected or ends[1]
                w = gates[expected - 1][0]
                require(
                    len(w) == 2
                    and abs(w[0] - w[1]) >= 2
                    and 2 * abs(w[0] - w[1]) >= wires,
                    "cut gate",
                )
            require(checkpoint == expected, "checkpoint location")
            if checkpoint:
                require(
                    all(
                        type(v) is float and math.isfinite(v) and v >= 0 for v in values
                    ),
                    "checkpoint errors",
                )
                accepted = agreed and values[0] <= 2.5e-6 and values[1] <= 2.5e-5
            else:
                require(not agreed and values == (None, None), "unexpected checkpoint")
        require(not cut or accepted, "unverified route cut")
        if accepted:
            require(end == checkpoint and digits == 96, "checkpoint route")
        elif retry and basis == "parity":
            require(
                end == len(gates) and digits in (96, 192, 384, 768, 1536),
                "full parity retry",
            )
        elif retry:
            require(
                end in ends[1:3]
                and digits
                in ((96,) if end == ends[1] != ends[2] else (96, 192, 384, 768, 1536)),
                "retry route",
            )
        else:
            require(end == digits == 0, "fast route")
        require(
            (end, digits) == (probes[0]["prefix"], probes[0]["digits"]),
            "unstable route",
        )
    return probes[0]["prefix"]


def audit(
    folder: Path, *, product: bool = False, guarded: bool = False, framed: bool = False
) -> dict[str, Any]:
    from benchmarks.mps_balanced_reference import checked_sites
    from benchmarks.mps_forward_parity import (
        DRIVERS,
        FIDELITY_TOL,
        NORM_TOL,
        dense,
        fidelity,
        gate_digest,
        inner,
        qualifies,
    )
    from benchmarks.mps_frozen_inputs import trial_gates
    from benchmarks.mps_ring_audit import metric
    from benchmarks.mps_small_bonds_audit import latency, require

    raw = [
        json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()
    ]
    require(len(raw) == len(PAIRS + GRID), "coverage")
    # P120 reports predate intermediate precision checks. Never combine
    # the two formats, or infer a short route from an old report.
    formats = {"checkpoint" in x for row in raw for x in row.get("probes", [])}
    require(len(formats) <= 1, "mixed checkpoint formats")
    checkpoints = formats == {True}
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
        probes = row.get("probes", [])
        require((product and bool(probes)) if guarded else probes == [], "guard policy")
        require(
            row.get("framed", False) is framed and (not framed or guarded),
            "framed policy",
        )
        retry = (
            guard_route(
                probes,
                gates,
                framed=framed,
                wires=case.wires if framed and checkpoints else None,
            )
            if guarded
            else 0
        )
        if framed and probes[0]["basis"]:
            from flagquantum.simulation.mps.precision_frames import parity_gates

            parity = parity_gates(case.wires, [(w, m.cdouble()) for w, m in gates])
            require(
                probes[0]["basis"] == ("parity" if parity is not None else "schmidt"),
                "basis mismatch",
            )
        host = framed and bool(probes[0]["basis"]) and retry == 0
        if host:
            expected_swaps = sum(
                2 * (abs(w[0] - w[1]) - 1) for w, _ in gates if len(w) == 2
            )
            require(
                type(row["local_swaps"]) is int
                and row["local_swaps"] == expected_swaps
                and row["counts"]["swaps"] == 0,
                "local routing",
            )
        if case.family == "random" and not host:
            lengths = [
                abs(w[0] - w[1]) - 1
                for w, _ in gates[retry:]
                if len(w) == 2 and abs(w[0] - w[1]) >= 3
            ]
            count = row["counts"]["swaps"]
            require(type(count) is int and 0 < count <= 2 * sum(lengths), "swaps")
        if product:
            expected = (
                product_count(case.wires, case.cap, gates)
                if case.family == "random" and not host and not retry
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
        if guarded:
            result["guard"] = probes[0]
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
    parser.add_argument("--guarded", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--framed", action="store_true")
    args = parser.parse_args()
    if args.framed and not args.guarded:
        parser.error("--framed requires --guarded")
    if args.guarded and not args.product:
        parser.error("--guarded requires --product")
    if args.audit:
        torch.set_num_threads(1)
        report = audit(
            args.folder, product=args.product, guarded=args.guarded, framed=args.framed
        )
        print(json.dumps(report, allow_nan=False, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
    else:
        capture(
            args.folder, product=args.product, guarded=args.guarded, framed=args.framed
        )
