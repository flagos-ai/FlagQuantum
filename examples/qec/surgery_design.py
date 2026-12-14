"""Search analytical wide-circuit designs for adder and Ising benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from examples.qec.surgery_scale import _adder, _ising
from flagquantum.experimental.qec import optimize_surgery_resources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1000)
    parser.add_argument("--budget", type=int, default=8_000_000)
    parser.add_argument("--error-budget", type=float, default=0.01)
    args = parser.parse_args()
    if args.output.exists() or args.width < 4 or args.width % 2:
        parser.error("provide a new output path and an even width >= 4")
    results = []
    for name, source in (
        ("ripple_carry", _adder(args.width // 2 - 1)),
        ("ising", _ising(args.width)),
    ):
        report = optimize_surgery_resources(
            source,
            physical_qubit_budget=args.budget,
            error_budget=args.error_budget,
            cycle_ns=1000,
        )
        print(name, report["status"], flush=True)
        results.append(dict(algorithm=name, **report))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(results, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
