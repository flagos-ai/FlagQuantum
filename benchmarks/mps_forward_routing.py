"""Freeze a forward allocation before timing a separate fixed-suite replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any

from benchmarks.mps_forward_parity import FIDELITY_TOL, NORM_TOL, gates_for
from benchmarks.mps_sharded_forward import CASES
from benchmarks.mps_strong_scaling import _check, _rank_checks
from flagquantum.runtime.executors.mps.routing import select_forward_world

Row = dict[str, Any]
_MODES = (
    "placement",
    "cost_floor",
    "boundary_waves",
    "overlap_boundary_work",
    "inward_canonicalization",
    "planned_exchange",
    "structural_rank",
    "sharded_triton",
    "shard_buckets",
    "shard_streams",
    "boundary_buckets",
)
_OPTIONAL_MODES = (
    "outward_splits",
    "saturated_cuts",
    "exact_controls",
    "stream_ordered",
    "shard_svd_stats",
    "stagger_cuts",
    "projection_graphs",
    "batch_single_eigh",
    "grouped_residual",
    "reuse_forward_reports",
    "packed_forward_reports",
    "reuse_forward_schedule",
    "fused_report",
    "refine_projection",
    "narrow_jacobi",
    "controlled_projection",
    "fast_sweep",
    "deferred_sweep",
    "narrow_sweep",
    "long_sweep",
    "extended_prefix",
    "wide_prefix",
    "polar_sweep",
    "long_polar",
    "polar_pipeline",
    "expansion_buckets",
    "expansion_graph",
    "compact_gates",
    "edge_graphs",
    "edge_layers",
    "packed_sites",
    "bucket_graphs",
    "linked_projection",
    "half_projection",
    "defer_sends",
    "direct_p2p",
    "gram_graphs",
    "full_balance",
    "chain_graphs",
)


def _matching_modes(row: Row, modes: Row) -> bool:
    return all(
        row.get(key, False) is modes.get(key, False) for key in _OPTIONAL_MODES
    ) and all(row[k] == v for k, v in modes.items())


_ID = ("host_token", "device_token", "device_model", "torch_version")


def _fingerprint(name: str) -> str:
    case = CASES[name]
    h = hashlib.sha256(name.encode())
    for wires, matrix in gates_for(case):
        h.update(json.dumps(wires).encode())
        h.update(matrix.contiguous().numpy().tobytes())
    return h.hexdigest()


def _identity(row: Row) -> list[Row]:
    return [{k: r[k] for k in _ID} for r in row["rank_ownership"]]


def _validate(row: Row, name: str, world: int, base: Row, cpu: bool) -> None:
    if row["passed"] is not True:
        raise ValueError("Forward validation failed")
    if not cpu and not row.get("cuquantum_mps"):
        raise ValueError("Missing direct cuTensorNet MPS comparison")
    if len(row["samples_ms"]) < 5:
        raise ValueError("Insufficient timing samples")
    _rank_checks(row, cpu)
    _check(row, CASES[name], world, base, cpu_diagnostic=cpu)
    local = row["local_norm2"]
    if not (
        0 < local < math.inf
        and abs(local - row["norm2"]) == row["norm2_delta"] <= NORM_TOL
        and abs(row["local_fidelity_vs_untruncated"] - row["fidelity_vs_untruncated"])
        <= FIDELITY_TOL
        and abs(row["reference_norm2"] - base["reference_norm2"]) <= NORM_TOL
    ):
        raise ValueError("Reference or local agreement changed")


def _index(rows: list[Row], world: int) -> dict[str, Row]:
    indexed = {}
    for r in rows:
        name = next((n for n, c in CASES.items() if r["case"] == asdict(c)), None)
        if not name or name in indexed or r["world_size"] != world:
            raise ValueError("Duplicate, unknown or misplaced workload")
        indexed[name] = r
    return indexed


def compile_plan(reports: dict[int, list[Row]], *, cpu: bool) -> Row:
    if not reports or 1 not in reports or any(w < 1 or w & (w - 1) for w in reports):
        raise ValueError("Require a one-rank baseline and power-of-two sizes")
    table = {w: _index(rows, w) for w, rows in reports.items()}
    if set(table[1]) != set(CASES):
        raise ValueError("Incomplete fixed one-rank calibration")
    first = next(iter(table[1].values()))
    modes = {k: first[k] for k in _MODES}
    modes.update({k: True for k in _OPTIONAL_MODES if first.get(k, False)})
    identities: dict[str, list[Row]] = {}
    choices = {}
    rejected = []
    for name, case in CASES.items():
        base = table[1][name]
        qualified = {}
        for w in sorted(table):
            if w > case.wires:
                rejected.append(
                    dict(case=name, world_size=w, error="More ranks than sites")
                )
                continue
            try:
                row = table[w][name]
                _validate(row, name, w, base, cpu)
                if not _matching_modes(row, modes):
                    raise ValueError("Changed forward configuration")
                ids = _identity(row)
                if (
                    ids[0] != _identity(first)[0]
                    or identities.setdefault(str(w), ids) != ids
                ):
                    raise ValueError("Changed hardware or runtime")
                qualified[w] = row["samples_ms"]
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                if w == 1:
                    raise ValueError(f"Invalid baseline for {name}: {exc}") from exc
                rejected.append(dict(case=name, world_size=w, error=str(exc)))
        world = select_forward_world(qualified, available=max(reports))
        choices[name] = dict(
            world_size=world,
            fingerprint=_fingerprint(name),
            samples={str(w): times for w, times in qualified.items()},
        )
    return dict(
        version=1,
        cpu_diagnostic=cpu,
        modes=modes,
        identities=identities,
        choices=choices,
        rejected=rejected,
        scalability_claim_allowed=False,
        release_gate_allowed=False,
    )


def replay_names(
    plan: Row, identities: list[Row], modes: Row, *, cpu: bool
) -> list[str]:
    world = len(identities)
    if (
        plan["version"] != 1
        or plan["cpu_diagnostic"] is not cpu
        or modes != plan["modes"]
        or identities != plan["identities"].get(str(world))
        or set(plan["choices"]) != set(CASES)
    ):
        raise ValueError("Plan, placement or forward options do not match calibration")
    selected = []
    for name, choice in plan["choices"].items():
        samples = {int(w): times for w, times in choice["samples"].items()}
        if (
            1 not in samples
            or choice["world_size"]
            != select_forward_world(samples, available=max(samples))
            or choice["fingerprint"] != _fingerprint(name)
        ):
            raise ValueError(f"Stale or inconsistent route for {name}")
        if world == choice["world_size"]:
            selected.append(name)
    if not selected:
        raise ValueError("No workloads assigned to this world size")
    return selected


def audit(
    plan: Row, reports: dict[int, list[Row]], trials: dict[int, list[Row]]
) -> Row:
    """Recompute choices using calibration only, then score unseen timings."""
    cpu = plan["cpu_diagnostic"]
    if compile_plan(reports, cpu=cpu) != plan or set(trials) != set(reports):
        raise ValueError("Changed plan or incomplete independent sweep")
    data = {w: _index(rows, w) for w, rows in trials.items()}
    comparison = []
    for name, choice in plan["choices"].items():
        world = choice["world_size"]
        times = {}
        for key, samples in choice["samples"].items():
            w = int(key)
            row = data[w][name]
            base = data[1][name]
            _validate(row, name, w, base, cpu)
            if (
                row["samples_ms"] == samples
                or _identity(row) != plan["identities"][key]
                or not _matching_modes(row, plan["modes"])
            ):
                raise ValueError("Reused calibration or changed measurement conditions")
            times[w] = row["median_ms"]
        t = times[world]
        comparison.append(
            dict(
                case=name,
                world_size=world,
                median_ms=t,
                one_ms=times[1],
                speedup=times[1] / t,
                best_world=min(times, key=times.__getitem__),
                best_ms=min(times.values()),
                overhead_vs_best=t / min(times.values()) - 1,
                regressed=t > 1.05 * times[1],
            )
        )
    return dict(
        comparison=comparison,
        geomean_vs_one=statistics.geometric_mean(x["speedup"] for x in comparison),
        regressions=[x["case"] for x in comparison if x["regressed"]],
        rejected=plan["rejected"],
        scalability_claim_allowed=False,
        release_gate_allowed=False,
    )


def audit_replay(
    plan: Row, digest: str, trials: dict[int, list[Row]], runs: dict[int, list[Row]]
) -> list[Row]:
    """Require exactly one real execution per fixed case on its chosen group."""
    expected = {choice["world_size"] for choice in plan["choices"].values()}
    if expected != set(runs):
        raise ValueError("Incomplete or unexpected replay groups")
    baseline = _index(trials[1], 1)
    comparison = []
    for w, rows in sorted(runs.items()):
        holdout = _index(trials[w], w)
        names = replay_names(
            plan, plan["identities"][str(w)], plan["modes"], cpu=plan["cpu_diagnostic"]
        )
        measured = _index(rows, w)
        if list(measured) != names:
            raise ValueError("Missing or misrouted replay case")
        for name, r in measured.items():
            if (
                r.get("route_plan_sha256") != digest
                or _identity(r) != plan["identities"][str(w)]
            ):
                raise ValueError("Wrong plan digest or placement")
            _validate(r, name, w, baseline[name], plan["cpu_diagnostic"])
            if (
                r["samples_ms"] == holdout[name]["samples_ms"]
                or r["samples_ms"] == plan["choices"][name]["samples"][str(w)]
            ):
                raise ValueError("Reused replay timings")
            comparison.append(
                dict(
                    case=name,
                    world_size=w,
                    median_ms=r["median_ms"],
                    speedup=baseline[name]["median_ms"] / r["median_ms"],
                    regressed=r["median_ms"] > 1.05 * baseline[name]["median_ms"],
                )
            )
    return comparison


def _load(paths: list[Path]) -> dict[int, list[Row]]:
    out = {}
    for path in paths:
        rows = json.loads(path.read_text())
        if not rows or rows[0]["world_size"] in out:
            raise ValueError("Missing or duplicate world")
        out[rows[0]["world_size"]] = rows
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", nargs="+", required=True, type=Path)
    p.add_argument("--cpu-diagnostic", action="store_true")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--trials", nargs="+", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--replay", nargs="+", type=Path)
    args = p.parse_args()
    reports = _load(args.calibration)
    if args.trials:
        if not args.output:
            p.error("--trials requires --output")
        plan = json.loads(args.plan.read_text())
        if plan["cpu_diagnostic"] is not args.cpu_diagnostic:
            p.error("Plan device mismatch")
        trials = _load(args.trials)
        result = audit(plan, reports, trials)
        if args.replay:
            executed = audit_replay(
                plan,
                hashlib.sha256(args.plan.read_bytes()).hexdigest(),
                trials,
                _load(args.replay),
            )
            result["replay"] = executed
            result["replay_geomean_vs_one"] = statistics.geometric_mean(
                r["speedup"] for r in executed
            )
            result["replay_regressions"] = [
                r["case"] for r in executed if r["regressed"]
            ]
        target = args.output
    else:
        if args.output or args.replay:
            p.error("--output and --replay require --trials")
        result = compile_plan(reports, cpu=args.cpu_diagnostic)
        target = args.plan
    with target.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    if (
        result["rejected"]
        or result.get("regressions")
        or result.get("replay_regressions")
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
