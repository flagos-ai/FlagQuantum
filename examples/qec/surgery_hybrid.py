"""Check a mixed Bell workload and a connected phase circuit on 100 wires."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import flagquantum as fq
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    optimize_surgery_resources,
    run_surgery_vm,
)


def _pairs() -> fq.Circuit:
    c = fq.Circuit(100)
    for q in range(0, 100, 2):
        c.h(q).cx(q, q + 1)
        if q in (0, 2):
            c.t(q).tdg(q + 1)
        c.cx(q, q + 1).h(q)
    return c


def _chain() -> fq.Circuit:
    c = fq.Circuit(100)
    for q in range(0, 100, 2):
        c.h(q).cx(q, q + 1)
    for q in range(2, 100, 2):
        c.cx(q, q - 1)
    c.t(0)
    for q in range(2, 100, 2):
        c.cx(q, q - 1)
    for q in range(0, 100, 2):
        c.cx(q, q + 1).h(q)
    return c


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory for plans and results"
    )
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    summary = []
    for name, c in (("pairs", _pairs()), ("chain", _chain())):
        choice = optimize_surgery_resources(
            c,
            error_budget=0.1,
            physical_qubit_budget=1000000,
            parallelism=(100,),
            distances=(3,),
            physical_error=0,
            raw_state_error=0,
        )
        plan = compile_surgery_execution(c, choice)
        with gzip.open(args.output / f"{name}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(plan, f, allow_nan=False)
        for label, p in (("ideal", 0), ("noisy", 0.001)):
            result = run_surgery_vm(
                plan,
                mode="hybrid",
                noise=p,
                seed=931,
                shots=args.shots,
                workers=args.workers,
                trace=True,
            )
            marginals = result["one_probabilities"]
            samples = result["sample_counts"]
            first = 1 if name == "chain" else 0
            valid = sum(n for bits, n in samples.items() if "1" not in bits[first:])
            if (
                sum(samples.values()) != args.shots
                or result["counts"]["wire_shot_cycles"]
                != 100 * args.shots * plan["cycles"]
            ):
                raise RuntimeError("missing samples or cycles")
            if not p and (
                valid != args.shots
                or max(marginals[first:]) > 1e-9
                or abs(marginals[0] - first * (2 - 2**0.5) / 4) > 1e-9
            ):
                raise RuntimeError("ideal reference mismatch")
            summary.append(
                dict(
                    circuit=name,
                    noise=p,
                    shots=args.shots,
                    cycles=plan["cycles"],
                    valid_samples=valid,
                    wire_zero_p1=marginals[0],
                    mean_check_error=sum(marginals[first:]) / (100 - first),
                    peak_bond=result["peak_bond"],
                )
            )
            print(summary[-1], flush=True)
            with (args.output / f"{name}-{label}.json").open(
                "x", encoding="utf-8"
            ) as f:
                json.dump(result, f, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
