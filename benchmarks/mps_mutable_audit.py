"""Check every measured state against the corresponding independent capped state."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import statistics
from pathlib import Path

import torch

from benchmarks.mps_balanced_reference import checked_sites
from benchmarks.mps_dual_graph import _graph_reason
from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    NORM_TOL,
    dense,
    expanded,
    fidelity,
    gate_digest,
    inner,
    qualifies,
    requires_unit_fidelity,
)
from benchmarks.mps_layer_parity import reference as random_ref
from benchmarks.mps_mutable_forward import (
    CAP16_PAIRS,
    WIDE_PAIRS,
    control_cases,
    control_spec,
    drivers_for,
    methods,
    schedule,
    variants,
)
from benchmarks.mps_ring_audit import metric
from benchmarks.mps_roundoff import GRID, PAIRS, guard_route
from benchmarks.mps_small_bonds_audit import latency, require


def same(a, b):
    return len(a) == len(b) and all(
        x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(a, b, strict=True)
    )


def validate(data, case, inputs, *, gesvdr=False):
    digests = [gate_digest(g) for g in inputs]
    require(
        data["name"] == case.name
        and data["digests"] == digests
        and len(set(digests)) == 2,
        "input identity",
    )
    require(
        set(data["builds"]) == {"graph", *drivers_for(gesvdr)}
        and all(type(t) is float and 0 < t < math.inf for t in data["builds"].values()),
        "build",
    )
    records = data["records"]
    require(
        [(j, v, k) for j, v, k, *_ in records]
        == [(j, v, k) for j, v, order in schedule(gesvdr) for k in order],
        "order",
    )
    require(
        all(type(t) is float and 0 < t < math.inf for _, _, _, t, _, _ in records),
        "latency",
    )


def verify_retries(records, interval):
    """Reconstruct the schedule before separating the parameter variants."""
    require(type(interval) is int and interval >= 1, "retry interval")
    remaining = failures = 0
    reasons = {}
    for _, v, k, _, r, _ in records:
        if k != "graph":
            continue
        if remaining:
            require(
                r["reason"] == "backoff"
                and type(r["invalid"]) is int
                and r["invalid"] == 0
                and r["infidelity"] is r["norm_delta"] is None,
                "retry backoff",
            )
            remaining -= 1
            continue
        reason = _graph_reason(r)
        require(reasons.setdefault(v, reason) == reason, "unstable probe")
        if reason == "accepted":
            failures = 0
        else:
            failures += 1
            if failures >= 2:
                remaining = interval - 1


def direct_comparison(variants, times):
    """Select by independent accuracy before testing graph-to-driver parity.

    Keep the fixed gesvd anchor and all release decisions separate. A
    faster eligible driver that disagrees cannot be replaced by a slower one.
    """
    common = set.intersection(*(set(row["independent"]) for row in variants))
    best = min(
        (k for k in drivers_for(True) if k in common), key=times.get, default=None
    )
    if best is None:
        return dict(best=None, aligned=None, speedup=None)
    checks = [check for row in variants for check in row["checks"]]
    infidelity = max(abs(1 - c[best]["vs_graph"]) for c in checks)
    norm_delta = max(abs(c["graph"]["norm2"] - c[best]["norm2"]) for c in checks)
    reference_delta = max(
        abs(c["graph"]["reference"] - c[best]["reference"]) for c in checks
    )
    aligned = (
        "graph" in common
        and infidelity <= FIDELITY_TOL
        and norm_delta <= NORM_TOL
        and reference_delta <= FIDELITY_TOL
    )
    # Keep the original selection fixed. Agreement between two methods
    # alone can conceal a common error relative to the capped reference.
    diagnostic = {}
    if all("anchor_fidelity" in row for row in variants):
        delta = max(c[k]["anchor_delta"] for c in checks for k in ("graph", best))
        diagnostic = dict(anchor_delta=delta, anchored=aligned and delta <= FIDELITY_TOL)
    return dict(
        **diagnostic,
        best=best,
        aligned=aligned,
        infidelity=infidelity,
        norm_delta=norm_delta,
        reference_delta=reference_delta,
        speedup=times[best] / times["graph"] if aligned else None,
    )


def job(data, variants, *, gesvdr=False):
    """Charge setup once and every call including initial and periodic probes."""
    totals = {
        k: math.fsum(r[3] for r in data["records"] if r[2] == k)
        for k in methods(gesvdr)
    }
    costs = {k: t + data["builds"].get(k, 0.0) for k, t in totals.items()}
    common = set.intersection(*(set(row["qualified"]) for row in variants))
    best = min(
        (k for k in drivers_for(gesvdr) if k in common), key=costs.get, default=None
    )
    ratio = costs[best] / costs["graph"] if best and "graph" in common else None
    return dict(
        **({"direct": direct_comparison(variants, costs)} if gesvdr else {}),
        case=data["name"],
        calls_ms=totals,
        with_build_ms=costs,
        guard_calls_ratio=totals["guard"] / totals["graph"],
        guard_job_ratio=costs["guard"] / costs["graph"],
        best=best,
        speedup=ratio,
    )


def verify_screening(records, gates, enabled):
    """Check that provisional splits reached a complete dual comparison."""
    budget = sum(2 * abs(w[0] - w[1]) - 1 for w, _ in gates if len(w) == 2)
    for _, _, k, _, report, _ in records:
        if k != "graph":
            continue
        count = report.get("screened", None if enabled else 0)
        require(type(count) is int and 0 <= count <= budget, "screened splits")
        if count:
            require(
                enabled
                and report.get("suffix_pending") is not True
                and report["reason"] in ("accepted", "disagreement", "invalid"),
                "screening policy",
            )
            if report["reason"] != "invalid":
                require(
                    report["invalid"] == 0
                    and report["infidelity"] is not None
                    and report["norm_delta"] is not None,
                    "screening comparison",
                )


def verify_native(
    records,
    native,
    *,
    preview=False,
    proposal=None,
    retry_invalid=False,
    refine_screened=False,
    retain_backoff_hint=False,
):
    """Verify learned routes and independently authorized preview proposals."""
    guard = {(j, v): r for j, v, k, _, r, _ in records if k == "guard"}
    hint = retained = None
    for j, v, k, _, r, _ in records:
        if k != "graph":
            continue
        # A second chance is authorized only on consecutive backoff calls.
        # verify_retries separately reconstructs the backoff schedule.
        learned = hint
        if retained and r["reason"] == "backoff":
            hint = retained
        retained = None
        require(("native" in r) == native, "native evidence")
        require(("preview" in r) == preview, "preview evidence")
        hit = r.get("native")
        require(("prefix_errors" in r) == preview, "prefix evidence")
        prefix = r.get("prefix_errors")
        if prefix is not None:
            require(
                proposal is not None
                and type(prefix) is tuple
                and len(prefix) == 2
                and all(type(x) is float and 0 <= x < math.inf for x in prefix)
                and r["reason"] != "backoff",
                "prefix metrics",
            )
        probe = r.get("preview")
        if probe is not None:
            require(
                prefix is not None
                and (prefix[0] > 1e-8 or prefix[1] > 1e-7)
                and type(probe) is tuple
                and len(probe) == 3
                and r["reason"] != "backoff",
                "preview proposal",
            )
            diff, delta, used = probe
            require(
                type(used) is bool
                and all(type(x) is float and 0 <= x < math.inf for x in (diff, delta)),
                "preview metrics",
            )
            require(r["suffix_pending"] is used, "preview capture")
            if used:
                require(
                    hit is not None
                    and r["reason"] == "disagreement"
                    and r["invalid"] == 0
                    and r["screened"] == 0
                    and (diff > 2.5e-6 or delta > 2.5e-5)
                    and (diff, delta) == (r["infidelity"], r["norm_delta"]),
                    "unverified preview",
                )
                hint = proposal
        require(("refined" in r) == refine_screened, "refinement evidence")
        refined = r.get("refined")
        if (
            refine_screened
            and preview
            and proposal is not None
            and r["reason"] == "accepted"
            and r["screened"] > 0
            and (r["infidelity"] > 1e-8 or r["norm_delta"] > 1e-7)
        ):
            require(type(refined) is bool and refined == (hit is not None), "refinement")
        else:
            require(refined is None, "unexpected refinement")
        if hit is not None:
            require(
                (r["reason"] != "accepted" or refined is True)
                and type(hit) is tuple
                and len(hit) == 4,
                "native hit",
            )
            if (
                retry_invalid
                and preview
                and hint is None
                and proposal is not None
                and r["reason"] == "invalid"
                and type(r.get("invalid")) is int
                and r["invalid"] > 0
            ):
                hint = proposal
            stop, cut, f, norm = hit
            expected = proposal if refined is True else hint
            require(type(stop) is int and (stop, cut) == expected, "unlearned cut")
            require(
                type(f) is float
                and 0 <= f <= 2.5e-6
                and type(norm) is float
                and 0 <= norm <= 2.5e-5,
                "native agreement",
            )
        elif r["reason"] != "accepted":
            probe = guard[j, v]
            hint = (
                (probe["prefix"], probe["route_cut"])
                if probe.get("route_cut")
                else None
            )
            if retain_backoff_hint and r["reason"] == "backoff" and not hint:
                retained = learned


def score(case, gates, ref, records, *, routed=False, native=False, gesvdr=False):
    groups = {k: [r for r in records if r[2] == k] for k in methods(gesvdr)}
    times = {k: latency([r[3] for r in group[1:]]) for k, group in groups.items()}
    decisions = [r[4]["reason"] for r in groups["graph"]]
    reason = decisions[0]
    guard_route(
        [r[4] for r in groups["guard"]],
        gates,
        framed=True,
        wires=case.wires,
        warmups=1,
        routed=routed,
    )
    ideal = (
        expanded(case.wires, gates, torch.device("cpu"))
        if case.family == "brickwork"
        else dense(case.wires, gates)
    )
    norm = inner(ref, ref).real
    anchor = metric(case, ref, ref, ideal, dtype=torch.complex128)["reference"]
    checks = []
    first = None
    valid = set(groups)
    independent = set(groups)
    for turn in zip(*groups.values(), strict=True):
        sites = {r[2]: r[5] for r in turn}
        if native and turn[0][4].get("native") is not None:
            require(turn[0][2] == "graph", "native order")
            require(
                abs(1 - fidelity(sites["graph"], sites["guard"])) <= FIDELITY_TOL
                and abs(
                    inner(sites["graph"], sites["graph"]).real
                    - inner(sites["guard"], sites["guard"]).real
                )
                <= NORM_TOL,
                "native retry",
            )
        elif decisions[len(checks)] != "accepted":
            require(same(sites["graph"], sites["guard"]), "retry")
        if first is not None and all(same(first[k], sites[k]) for k in groups):
            checks.append(checks[0])
            continue
        metrics = {
            k: metric(case, x, ref, ideal, dtype=torch.complex128)
            for k, x in sites.items()
        }
        for k, x in sites.items():
            metrics[k]["anchor_delta"] = abs(metrics[k]["reference"] - anchor)
            metrics[k]["strict"] = fidelity(x, sites["gesvd"])
            if gesvdr and k in drivers_for(True):
                metrics[k]["vs_graph"] = fidelity(x, sites["graph"])
        for k, m in metrics.items():
            if (
                abs(1 - m["capped"]) > FIDELITY_TOL
                or m["norm_delta"] > NORM_TOL
                or (
                    requires_unit_fidelity(case)
                    and (
                        abs(m["norm2"] - 1) > NORM_TOL
                        or abs(m["reference"] - 1) > FIDELITY_TOL
                    )
                )
            ):
                independent.discard(k)
            if not qualifies(metrics, k, case, capped_norm2=norm):
                valid.discard(k)
        checks.append(metrics)
        if first is None:
            first = sites
    best = min(
        (k for k in drivers_for(gesvdr) if k in valid), key=times.get, default=None
    )
    ratio = times[best] / times["graph"] if best and "graph" in valid else None
    result = dict(
        reason=reason,
        decisions=decisions,
        anchor_fidelity=anchor,
        anchor_delta=max(c["graph"]["anchor_delta"] for c in checks),
        passed="graph" in independent,
        independent=sorted(independent),
        qualified=sorted(valid),
        best=best,
        speedup=ratio,
        guard_ratio=times["guard"] / times["graph"],
        medians_ms=times,
        checks=checks,
    )
    if gesvdr:
        result["direct"] = direct_comparison([result], times)
    return result


def check_policy(data, inputs, early_check):
    from flagquantum.simulation.mps.dual_graph import _checkpoint

    require(data.get("early_check", False) is early_check, "early check")
    if not early_check or data["errors"]:
        return
    stop = _checkpoint(tuple(w for w, _ in inputs[0]))
    require(data["checkpoint"] == stop, "checkpoint")
    pending = bool(stop)
    for _, _, k, _, report, _ in data["records"]:
        if k != "graph":
            continue
        if report.get("prefix_errors") is not None:
            require(
                pending and data.get("preview_suffix") is True, "prefix after capture"
            )
        if report.get("preview") is not None:
            require(
                pending and data.get("preview_suffix") is True, "preview after capture"
            )
            if report["suffix_pending"] is True:
                require(report["reason"] == "disagreement", "preview rejection")
                continue
        if report.get("reason") == "backoff":
            require(report["suffix_pending"] is pending, "backoff capture")
            continue
        if report["suffix_pending"] is True:
            require(
                pending
                and report["reason"] == "invalid"
                and report["invalid"] > 0
                and report["infidelity"] is None
                and report["norm_delta"] is None,
                "prefix rejection",
            )
        else:
            require(report["suffix_pending"] is False, "suffix status")
            pending = False
    require(data["suffix_pending"] is pending, "lazy suffix")


def audit(
    folder,
    reference=None,
    *,
    early_check=False,
    routed=False,
    retry_interval=1,
    controls=False,
    wide=False,
    cap16=False,
    native=False,
    screen_tails=False,
    gesvdr=False,
    parallel_retry=False,
    retry_invalid=False,
    refine_screened=False,
    retain_backoff_hint=False,
    group_bonds=False,
    shared_jacobi=False,
    sweep_peak=False,
    fuse_layout=False,
    parallel_compile=False,
    overlap_probe=False,
    preview_suffix=False,
):
    require(not fuse_layout or shared_jacobi, "fused layout policy")
    require(not sweep_peak or shared_jacobi, "sweep peak policy")
    raw = [
        json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()
    ]
    require(not parallel_compile or shared_jacobi, "parallel compile policy")
    require(not (wide and cap16), "mixed wide suites")
    require(not (wide or cap16) or (not controls and gesvdr), "wide protocol")
    cases = control_cases() if controls else PAIRS + GRID
    if wide or cap16:
        cases = CAP16_PAIRS if cap16 else WIDE_PAIRS
    require(len(raw) == len(cases), "coverage")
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
    jobs = []
    rows = []
    for (source, case), row in zip(cases, raw, strict=True):
        require(
            row["name"] == case.name and all(row[k] == v for k, v in env.items()),
            "run identity",
        )
        blob = (folder / (case.name + ".pt")).read_bytes()
        require(hashlib.sha256(blob).hexdigest() == row["sha256"], "digest")
        data = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
        require(data["errors"] == row["errors"], "errors")
        require(
            data.get("retain_backoff_hint", False) is retain_backoff_hint
            and (not retain_backoff_hint or native),
            "backoff hint protocol",
        )
        require(
            data.get("parallel_retry", False) is parallel_retry
            and (not parallel_retry or native),
            "parallel retry protocol",
        )
        require(data.get("group_bonds", False) is group_bonds, "bond grouping protocol")
        require(data.get("fuse_layout", False) is fuse_layout, "fused layout protocol")
        require(data.get("sweep_peak", False) is sweep_peak, "sweep peak protocol")
        require(data.get("shared_jacobi", False) is shared_jacobi, "shared Jacobi protocol")
        require(
            data.get("parallel_compile", False) is parallel_compile,
            "parallel compile protocol",
        )
        require(data.get("overlap_probe", False) is overlap_probe, "probe protocol")
        require(data.get("gesvdr", False) is gesvdr, "driver protocol")
        require(data.get("wide", False) is wide, "wide suite")
        require(data.get("cap16", False) is cap16, "cap16 suite")
        inputs = variants(source, prefix=case if wide or cap16 else None)
        require(
            data.get("refine_screened", False) is refine_screened
            and (not refine_screened or preview_suffix)
            and data.get("retry_invalid", False) is retry_invalid
            and (not retry_invalid or preview_suffix)
            and data.get("preview_suffix", False) is preview_suffix
            and (
                not preview_suffix
                or (native and early_check and screen_tails and routed)
            ),
            "preview policy",
        )
        require(data.get("screen_tails", False) is screen_tails, "screening mode")
        require(
            data.get("native", False) is native and (not native or routed),
            "native policy",
        )
        require(
            data.get("control", {}) == (control_spec(case, inputs) if controls else {}),
            "control protocol",
        )
        require(data.get("routed", False) is routed, "routed precision")
        interval = data.get("retry_interval", 1)
        require(
            type(interval) is int
            and interval == retry_interval
            and type(retry_interval) is int
            and interval >= 1,
            "retry interval",
        )
        check_policy(data, inputs, early_check)
        if not data["errors"]:
            validate(data, case, inputs, gesvdr=gesvdr)
            verify_screening(data["records"], inputs[0], screen_tails)
            verify_retries(data["records"], interval)
            proposal = None
            if preview_suffix and data["checkpoint"]:
                from types import SimpleNamespace

                from flagquantum.simulation.mps.controlled import diagonal_cycle_closure
                from flagquantum.simulation.mps.native_prefix import route_hint
                from flagquantum.simulation.mps.precision_prefix import _parity_eligible

                # Replay the eligibility checks on the graph construction input.
                initial = inputs[1]
                ops = tuple(
                    SimpleNamespace(
                        name="prebuilt", params={}, metadata={}, wires=w, matrix=m
                    )
                    for w, m in initial
                )
                if case.cap <= 4:
                    eligible = not _parity_eligible(case.wires, initial)
                else:
                    eligible = diagonal_cycle_closure(ops, case.wires) is None
                if eligible:
                    proposal = route_hint(case.wires, initial)
            verify_native(
                data["records"],
                native,
                preview=preview_suffix,
                proposal=proposal,
                retry_invalid=retry_invalid,
                refine_screened=refine_screened,
                retain_backoff_hint=retain_backoff_hint,
            )
            if reference is not None:
                ref = reference(case, inputs[0])
            elif wide or cap16 or (source, case) in PAIRS:
                ref = random_ref(case, inputs[0])[0]
            else:
                ref = checked_sites(case, inputs[0])
            if ref is None:
                data["errors"]["reference"] = "unresolved"
        if data["errors"]:
            jobs.append(dict(case=case.name, errors=data["errors"], speedup=None))
            rows.extend(
                dict(
                    case=case.name,
                    variant=v,
                    errors=data["errors"],
                    passed=False,
                    speedup=None,
                )
                for v in range(2)
            )
            continue
        # Complex conjugation commutes with the gate contractions and SVD
        # with conjugated singular vectors, preserving the reference tie choice.
        other = [x.conj_physical() for x in ref]
        separation = 1 - fidelity(ref, other)
        require(separation > 10 * FIDELITY_TOL, "indistinguishable states")
        for v, g in enumerate(inputs):
            result = score(
                case,
                g,
                other if v else ref,
                [r for r in data["records"] if r[1] == v],
                routed=routed,
                native=native,
                gesvdr=gesvdr,
            )
            rows.append(
                dict(
                    case=case.name,
                    variant=v,
                    errors={},
                    separation=separation,
                    **result,
                )
            )
        jobs.append(job(data, rows[-2:], gesvdr=gesvdr))
    mean = (
        statistics.geometric_mean(r["speedup"] for r in rows)
        if all(r["speedup"] for r in rows)
        else None
    )
    return dict(
        environment=env,
        early_check=early_check,
        routed=routed,
        retry_interval=retry_interval,
        jobs=jobs,
        rows=rows,
        strict_speedup=None if controls else mean,
        control_speedup=mean if controls else None,
        controls=controls,
        wide=wide,
        cap16=cap16,
        native=native,
        screen_tails=screen_tails,
        gesvdr=gesvdr,
        parallel_retry=parallel_retry,
        retry_invalid=retry_invalid,
        refine_screened=refine_screened,
        retain_backoff_hint=retain_backoff_hint,
        group_bonds=group_bonds,
        shared_jacobi=shared_jacobi,
        sweep_peak=sweep_peak,
        fuse_layout=fuse_layout,
        parallel_compile=parallel_compile,
        overlap_probe=overlap_probe,
        preview_suffix=preview_suffix,
        release_gate_allowed=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    torch.set_num_threads(1)
    parser.add_argument("--early-check", action="store_true")
    parser.add_argument("--routed", action="store_true")
    parser.add_argument("--retry-interval", type=int, default=1)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--screen-tails", action="store_true")
    parser.add_argument("--refine-screened", action="store_true")
    parser.add_argument("--retain-backoff-hint", action="store_true")
    parser.add_argument("--retry-invalid", action="store_true")
    parser.add_argument("--preview-suffix", action="store_true")
    parser.add_argument("--gesvdr", action="store_true")
    parser.add_argument("--overlap-probe", action="store_true")
    parser.add_argument("--parallel-retry", action="store_true")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--cap16", action="store_true")
    parser.add_argument("--group-bonds", action="store_true")
    parser.add_argument("--fuse-layout", action="store_true")
    parser.add_argument("--sweep-peak", action="store_true")
    parser.add_argument("--shared-jacobi", action="store_true")
    parser.add_argument("--parallel-compile", action="store_true")
    args = parser.parse_args()
    result = audit(
        args.folder,
        early_check=args.early_check,
        routed=args.routed,
        retry_interval=args.retry_interval,
        controls=args.controls,
        wide=args.wide,
        cap16=args.cap16,
        native=args.native,
        screen_tails=args.screen_tails,
        gesvdr=args.gesvdr,
        parallel_retry=args.parallel_retry,
        retry_invalid=args.retry_invalid,
        refine_screened=args.refine_screened,
        retain_backoff_hint=args.retain_backoff_hint,
        group_bonds=args.group_bonds,
        shared_jacobi=args.shared_jacobi,
        sweep_peak=args.sweep_peak,
        fuse_layout=args.fuse_layout,
        parallel_compile=args.parallel_compile,
        overlap_probe=args.overlap_probe,
        preview_suffix=args.preview_suffix,
    )
    print(json.dumps(result, allow_nan=False))
    if (result["control_speedup" if args.controls else "strict_speedup"] or 0) < 1.5:
        raise SystemExit(1)
