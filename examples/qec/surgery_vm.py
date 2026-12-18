"""Run the patch VM on a compressed plan and optional timed event file."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from flagquantum.experimental.qec import run_surgery_vm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("control", "statevector", "continuous", "parallel", "hybrid"),
        default="statevector",
    )
    parser.add_argument("--max-bond", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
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
    parser.add_argument("--noise", type=float, default=0)
    parser.add_argument("--shots", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--faults", type=Path, help="JSON array of local fault addresses"
    )
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--window", type=int, default=9)
    parser.add_argument("--commit", type=int, default=3)
    args = parser.parse_args()
    profile = (
        json.loads(args.decoder_profile.read_text(encoding="utf-8"))
        if args.decoder_profile
        else None
    )
    if args.output.exists():
        parser.error("use a new output path")
    with gzip.open(args.plan, "rt", encoding="utf-8") as f:
        plan = json.load(f)
    options = dict(
        mode=args.mode,
        workers=args.workers,
        max_bond=args.max_bond,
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
        shots=args.shots,
        seed=args.seed,
        trace=args.trace,
        window=args.window,
        commit=args.commit,
        faults=json.loads(args.faults.read_text(encoding="utf-8"))
        if args.faults
        else (),
    )
    if args.events:
        with gzip.open(args.events, "rt", encoding="utf-8") as f:
            result = run_surgery_vm(plan, map(json.loads, f), **options)
    else:
        result = run_surgery_vm(plan, **options)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
