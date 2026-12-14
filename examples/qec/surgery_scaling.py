"""Run a fixed distance sweep and independently check a selected Bell plan."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import flagquantum as fq
from examples.qec.surgery_hybrid import _pairs
from flagquantum.experimental.qec import (
    run_surgery_vm,
    select_surgery_distance,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=("bell", "pairs"), required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for the report and any selected plan",
    )
    parser.add_argument("--distances", type=int, nargs="+", default=(3, 5, 7))
    parser.add_argument("--target-error", type=float, default=0.01)
    parser.add_argument(
        "--factory-noise",
        type=float,
        help="A factory physical error rate (hybrid only)",
    )
    parser.add_argument(
        "--pooled",
        action="store_true",
        help="Share accepted states across reserved lanes",
    )
    parser.add_argument(
        "--elastic",
        action="store_true",
        help="Pool across batches and dispatch gates at runtime",
    )
    parser.add_argument(
        "--matching-backend",
        choices=("pymatching", "native", "fused"),
        default="pymatching",
    )
    parser.add_argument("--decoder-count", type=int, default=1)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--decoder-profile", type=Path)
    parser.add_argument("--controller-latency", type=int, default=0)
    parser.add_argument("--decoder-rounds-per-cycle", type=int)
    parser.add_argument("--feedback-deadline", type=int)
    parser.add_argument("--noise", type=float, default=0.001)
    parser.add_argument("--physical-qubit-budget", type=int, default=1000000)
    parser.add_argument("--final-lanes", type=int, nargs="+")
    parser.add_argument(
        "--retry-plan",
        type=int,
        nargs="+",
        action="append",
        help="Attempts per stage, repeat for each candidate",
    )
    parser.add_argument("--shots", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    profile = (
        json.loads(args.decoder_profile.read_text(encoding="utf-8"))
        if args.decoder_profile
        else None
    )
    wide = args.workload == "pairs"
    c = _pairs() if wide else fq.Circuit(2).h(0).cx(0, 1).cx(0, 1).h(0)
    expected = "0" * (100 if wide else 2)
    shots = args.shots if args.shots is not None else (1024 if wide else 8192)
    seed = args.seed if args.seed is not None else (2026 if wide else 2027)
    if args.output.exists():
        parser.error("use a new output directory")
    report = select_surgery_distance(
        c,
        expected=expected,
        target_error=args.target_error,
        physical_qubit_budget=args.physical_qubit_budget,
        noise=args.noise,
        factory_noise=args.factory_noise,
        pooled=args.pooled,
        elastic=args.elastic,
        controller_latency=args.controller_latency,
        decoder_rounds_per_cycle=args.decoder_rounds_per_cycle,
        feedback_deadline=args.feedback_deadline,
        decoder_count=args.decoder_count,
        streaming=args.streaming,
        decoder_profile=profile,
        matching_backend=args.matching_backend,
        distances=tuple(args.distances),
        final_lanes=tuple(args.final_lanes) if args.final_lanes else None,
        retry_plans=tuple(map(tuple, args.retry_plan)) if args.retry_plan else None,
        shots=shots,
        workers=args.workers,
        seed=seed,
    )
    # Use new samples only after selection. Keep them out of the decision.
    plan = report["plan"]
    if plan is not None:
        fresh_seed = seed ^ (1 << 62)
        replay = run_surgery_vm(
            plan,
            mode="hybrid",
            shots=shots,
            noise=args.noise,
            factory_noise=args.factory_noise,
            pooled=args.pooled,
            elastic=args.elastic,
            controller_latency=args.controller_latency,
            decoder_rounds_per_cycle=args.decoder_rounds_per_cycle,
            feedback_deadline=args.feedback_deadline,
            decoder_count=args.decoder_count,
            streaming=args.streaming,
            decoder_profile=profile,
            matching_backend=args.matching_backend,
            seed=fresh_seed,
            workers=args.workers,
        )
        failures = shots - replay["sample_counts"].get(expected, 0)
        report["holdout"] = dict(
            seed=fresh_seed,
            shots=shots,
            failures=failures,
            failure_rate=failures / shots,
        )
        if args.elastic:
            report["holdout"].update(
                mean_cycles=replay["mean_cycles"],
                cycle_histogram=replay["cycle_histogram"],
            )
        if "controller" in replay:
            report["holdout"]["controller"] = replay["controller"]
        if "factory" in replay:
            report["holdout"]["factory"] = replay["factory"]
            report["holdout"]["output_errors"] = (
                failures
                - replay["factory"]["aborted_shots"]
                - replay.get("controller", {}).get("timeout_shots", 0)
            )
    args.output.mkdir(parents=True, exist_ok=False)
    if plan is not None:
        with gzip.open(args.output / "selected.json.gz", "wt", encoding="utf-8") as f:
            json.dump(plan, f, allow_nan=False)
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    for row in report["candidates"]:
        print({k: v for k, v in row.items() if k not in ("counts", "layout")})
    print(report["status"], report["selected_distance"], report.get("holdout"))


if __name__ == "__main__":
    main()
