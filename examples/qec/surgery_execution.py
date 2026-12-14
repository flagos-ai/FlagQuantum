"""Export a selected design and an optional time-ordered instruction stream."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from examples.qec.surgery_scale import _adder, _ising
from flagquantum.core.ir import CircuitIR
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    iter_surgery_instructions,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        required=True,
        help="Optimizer report or design benchmark array",
    )
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument(
        "--ir", type=Path, help="CircuitIR JSON, optional for built-in benchmarks"
    )
    parser.add_argument("--plan", type=Path, required=True, help="New gzip JSON plan")
    parser.add_argument("--events", type=Path, help="New gzip JSON Lines event stream")
    args = parser.parse_args()
    if args.plan.exists() or (
        args.events
        and (args.events.exists() or args.events.resolve() == args.plan.resolve())
    ):
        parser.error("use distinct new output paths")
    reports = json.loads(args.report.read_text(encoding="utf-8"))
    if isinstance(reports, dict):
        reports = [reports]
    if not 0 <= args.index < len(reports):
        parser.error("invalid report index")
    report = reports[args.index]
    if args.ir:
        source = CircuitIR.from_dict(json.loads(args.ir.read_text(encoding="utf-8")))
    elif report.get("algorithm") == "ising":
        source = _ising(report["logical_qubits"])
    elif report.get("algorithm") == "ripple_carry":
        source = _adder(report["logical_qubits"] // 2 - 1)
    else:
        parser.error("provide the matching source with --ir")
    plan = compile_surgery_execution(source, report)
    with gzip.open(args.plan, "xt", encoding="utf-8", compresslevel=3) as f:
        json.dump(plan, f, allow_nan=False, separators=(",", ":"))
    if args.events:
        with gzip.open(args.events, "xt", encoding="utf-8", compresslevel=3) as f:
            for event in iter_surgery_instructions(plan):
                f.write(
                    json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n"
                )
    print(json.dumps(plan["validation"]))


if __name__ == "__main__":
    main()
