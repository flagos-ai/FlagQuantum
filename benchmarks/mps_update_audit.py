"""Check every parameter update against a fresh independent high-precision MPS."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from itertools import groupby
from pathlib import Path

import torch

from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    NORM_TOL,
    dense,
    fidelity,
    gate_digest,
    inner,
    requires_unit_fidelity,
)
from benchmarks.mps_frozen_inputs import update_cases
from benchmarks.mps_layer_parity import reference
from benchmarks.mps_mutable_audit import direct_comparison, same, verify_retries
from benchmarks.mps_mutable_forward import drivers_for
from benchmarks.mps_ring_audit import metric
from benchmarks.mps_small_bonds_audit import require
from benchmarks.mps_update_forward import POLICIES, schedule, visit_count
from flagquantum.simulation.mps.native_prefix import route_hint


def _verify_modes(out, proposal):
    original = out["before"]
    report = original[2]
    require(report["refined"] is None, "baseline refinement")
    for name, ft, nt in (("after", 1e-8, 1e-7), ("select", 2.5e-7, 2.5e-6)):
        result = out[name]
        hit = result[2]["refined"]
        require(dict(result[2], refined=None) == report, "graph decision")
        needed = (
            proposal is not None
            and report["reason"] == "accepted"
            and report["screened"] > 0
            and (report["infidelity"] > ft or report["norm_delta"] > nt)
        )
        require(type(hit) is bool if needed else hit is None, "probe threshold")
        if hit:
            native = result[3]
            require(
                native is not None
                and native[:2] == proposal
                and 0 <= native[2] <= 2.5e-6
                and 0 <= native[3] <= 2.5e-5,
                "native refinement",
            )
            x, y = original[1], result[1]
            require(
                abs(1 - fidelity(x, y)) <= 2.5e-6
                and abs(inner(x, x).real - inner(y, y).real) <= 2.5e-5,
                "graph agreement",
            )
        else:
            require(
                same(original[1], result[1]) and original[3:] == result[3:],
                "unchanged result",
            )
        if name == "select" and needed:
            require(
                same(out["after"][1], result[1]) and out["after"][2:] == result[2:],
                "shared refinement",
            )


def _score(case, target, ideal, anchor, out, policies):
    checks = {}
    for k, (ms, sites, *_) in out.items():
        require(type(ms) is float and 0 < ms < math.inf, "elapsed time")
        m = metric(case, sites, target, ideal, dtype=torch.complex128)
        m["ok"] = (
            abs(1 - m["capped"]) <= FIDELITY_TOL
            and m["norm_delta"] <= NORM_TOL
            and (
                not requires_unit_fidelity(case)
                or (
                    abs(1 - m["reference"]) <= FIDELITY_TOL
                    and abs(m["norm2"] - 1) <= NORM_TOL
                )
            )
        )
        m["anchor_delta"] = abs(m["reference"] - anchor)
        if k not in policies:
            m["vs"] = {z: fidelity(sites, out[z][1]) for z in policies}
        checks[k] = m
    return checks


def _direct(row, policy):
    checks = [
        dict(
            graph=q[policy],
            **{d: dict(q[d], vs_graph=q[d]["vs"][policy]) for d in drivers_for(True)},
        )
        for q in row["checks"]
    ]
    variant = dict(
        checks=checks,
        independent=[
            "graph" if z == policy else z
            for z in row["independent"]
            if z == policy or z not in POLICIES
        ],
        anchor_fidelity=row["anchor_fidelity"],
    )
    times = row["times"]
    return direct_comparison([variant], dict(times, graph=times[policy]))


def _retention_reports(out, proposal):
    standard, retained = out["standard"], out["retained"]
    require(standard[2] == retained[2], "changed graph decision")
    if standard[2]["reason"] == "accepted" or standard[5] == retained[5]:
        require(
            same(standard[1], retained[1]) and standard[3:5] == retained[3:5],
            "unexpected state change",
        )
    result = {}
    for k, (_, _, report, native, _, prior, current) in out.items():
        learned, extra, remaining = prior
        hint, held, pending = current
        backoff = report["reason"] == "backoff"
        require(
            type(pending) is int and 0 <= pending <= 10 and backoff == (remaining > 0),
            "backoff entry",
        )
        needed = (
            proposal is not None
            and report["reason"] == "accepted"
            and report["screened"] > 0
            and (report["infidelity"] > 1e-8 or report["norm_delta"] > 1e-7)
        )
        if needed:
            require(report["refined"] is (native is not None), "refinement result")
        else:
            require(report["refined"] is None, "unexpected refinement")
        if report["reason"] == "accepted":
            require(
                hint == learned and pending == 0 and (needed or native is None),
                "accepted route",
            )
        if backoff:
            require(pending == remaining - 1, "backoff countdown")
        require(hint is None or hint == proposal, "hint identity")
        expected = (
            learned
            if k == "retained" and backoff and pending and hint is None
            else None
        )
        require(held == expected, "single retained cut")
        if native is not None:
            stop, cut, diff, norm = native
            require(
                (stop, cut) == proposal and 0 <= diff <= 2.5e-6 and 0 <= norm <= 2.5e-5,
                "native agreement",
            )
            if backoff:
                require(hint == (learned or extra) == proposal, "backoff route")
        result[k] = dict(report, prior=prior, current=current, native=native)
    return result


def _case(folder, profile, index, seed, case, gates, target, digits):
    digest = gate_digest(gates)
    require(target is not None, "unresolved reference")
    proposal = route_hint(case.wires, gates)
    ideal = dense(case.wires, gates)
    anchor = metric(case, target, target, ideal, dtype=torch.complex128)["reference"]
    methods = schedule(profile, 0, 0)
    policies = tuple(k for k in methods if k not in drivers_for(True))
    times = {k: [] for k in methods}
    checks, reports = [], []
    for j in range(visit_count(profile)):
        name, actual, out = torch.load(
            folder / f"{seed}-{j}.pt", weights_only=True, map_location="cpu"
        )
        require((name, actual) == (case.name, digest), "input identity")
        require(tuple(out) == schedule(profile, index, j), "rotation")
        if profile == "retention":
            reports.append(_retention_reports(out, proposal))
        else:
            _verify_modes(out, proposal)
            reports.append({k: out[k][2] for k in policies})
        checks.append(_score(case, target, ideal, anchor, out, policies))
        if j:
            for k in methods:
                times[k].append(out[k][0])
    independent = [k for k in methods if all(q[k]["ok"] for q in checks)]
    errors = {k: max(q[k]["anchor_delta"] for q in checks) for k in policies}
    row = dict(
        seed=seed,
        case=case.name,
        digest=digest,
        digits=digits,
        independent=sorted(independent),
        checks=checks,
        reports=reports,
        times={k: statistics.median(v) for k, v in times.items()},
        anchor_fidelity=anchor,
        max_error=errors,
        passed={k: k in independent and errors[k] <= FIDELITY_TOL for k in policies},
    )
    if profile == "direct":
        row["direct"] = {k: _direct(row, k) for k in policies}
    return row


def audit(folder, profile, *, solve=reference):
    rows = []
    inputs = update_cases(calibration=profile == "training")
    for case, group in groupby(inputs, key=lambda x: x[1]):
        batch = [
            _case(folder, profile, i, seed, case, gates, *solve(case, gates))
            for i, (seed, _, gates) in enumerate(group)
        ]
        # Reassemble the actual replay order, including warmups. A given
        # input can see a different retry schedule in different rotations.
        for k in batch[0]["passed"]:
            records = [
                (j, row["seed"], "graph", None, row["reports"][j][k], None)
                for j in range(visit_count(profile))
                for row in batch
            ]
            interval = 1 if profile == "probe" and k != "backoff" else 11
            verify_retries(records, interval)
            if profile == "retention":
                previous = (None, None, 0)
                for _, _, _, _, report, _ in records:
                    require(report["prior"] == previous, "backoff history")
                    previous = report["current"]
        rows.extend(batch)
    return rows


def summarize(rows):
    """Keep missing drivers and failed cases out of whole-suite claims."""
    policies = rows[0]["passed"]
    result = {}
    baseline = "standard" if "standard" in policies else "before"
    for k in policies:
        failed = [r["seed"] for r in rows if not r["passed"][k]]
        ratios = {r["seed"]: r["times"][baseline] / r["times"][k] for r in rows}
        item = dict(
            failed=failed,
            max_error=max(r["max_error"][k] for r in rows),
            slower_than_baseline=[s for s, ratio in ratios.items() if ratio < 1 / 1.05],
            baseline_speedup=statistics.geometric_mean(ratios.values()),
            attempts=sum(
                report[k]["refined"] is not None for r in rows for report in r["reports"]
            ),
            accepted_refinements=sum(
                report[k]["refined"] is True for r in rows for report in r["reports"]
            ),
        )
        if "direct" in rows[0]:
            direct = {r["seed"]: r["direct"][k] for r in rows}
            eligible = [d["speedup"] for d in direct.values() if d.get("anchored")]
            item.update(
                no_driver=[s for s, d in direct.items() if d["best"] is None],
                unaligned=[
                    s for s, d in direct.items() if d["best"] and not d.get("anchored")
                ],
                aligned_count=len(eligible),
                aligned_speedup=statistics.geometric_mean(eligible) if eligible else None,
                suite_speedup=(
                    statistics.geometric_mean(eligible)
                    if len(eligible) == len(rows) and not failed
                    else None
                ),
            )
        result[k] = item
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--profile", choices=["direct", "training", "probe", "retention"],
        default="direct",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = audit(args.folder, args.profile)
    print(json.dumps(dict(rows=rows, summary=summarize(rows)), allow_nan=False))
