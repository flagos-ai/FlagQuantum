"""Select a routed surgery configuration under a physical-qubit budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from examples.qec.surgery_benchmark import _cases, _links
from flagquantum.core.ir import CircuitIR
from flagquantum.experimental.qec import optimize_surgery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ir", type=Path, help="CircuitIR JSON, default phase estimation"
    )
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--noise", type=float, default=0.001)
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=6042)
    parser.add_argument("--cycle-ns", type=float)
    parser.add_argument("--max-factories", type=int, default=2)
    parser.add_argument("--distances", type=int, nargs="+", default=(3, 5, 7))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output path")
    if args.ir:
        ir = CircuitIR.from_dict(json.loads(args.ir.read_text(encoding="utf-8")))
        links = None
    else:
        ir = next(c for name, c, _ in _cases() if name == "phase_estimation").to_ir()
        links = _links(ir.n_wires)
    report = optimize_surgery(
        ir,
        target_fidelity=args.target,
        physical_qubit_budget=args.budget,
        noise=args.noise,
        shots=args.shots,
        seed=args.seed,
        max_factories=args.max_factories,
        distances=tuple(args.distances),
        cycle_ns=args.cycle_ns,
        tile_links=links,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(report["status"], args.output)


if __name__ == "__main__":
    main()
