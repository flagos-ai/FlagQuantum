"""Decode across logical operations and simulate finite factory queues per trajectory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import flagquantum as fq
from flagquantum.core.ir import CircuitIR
from flagquantum.experimental.qec import run_surgery as run
from flagquantum.qec._surgery.execution.runtime import _apply_window as _apply_window
from flagquantum.qec._surgery.execution.runtime import _run as _run
from flagquantum.qec._surgery.execution.runtime import _sample as _sample
from flagquantum.qec._surgery.execution.runtime import _Supply as _Supply


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ir", type=Path)
    group.add_argument("--plan", type=Path)
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--factory-distance", type=int)
    parser.add_argument("--factories", type=int, default=1)
    parser.add_argument("--noise", type=float, default=0.001)
    parser.add_argument("--shots", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-wait-noise", action="store_true")
    parser.add_argument("--export", type=Path)
    parser.add_argument(
        "--window",
        type=int,
        default=0,
        help="Minimum detector rounds per sliding window, zero for full matching",
    )
    parser.add_argument(
        "--commit", type=int, help="Rounds committed per window, default one third"
    )
    parser.add_argument("--feedback-cycles", type=int, default=0)
    parser.add_argument(
        "--route",
        action="store_true",
        help="Use physical patch transfers with gate noise",
    )
    parser.add_argument(
        "--swap-error",
        type=float,
        help="Override SWAP depolarization and enable routing",
    )
    parser.add_argument(
        "--blocked", nargs=2, type=int, action="append", default=[], metavar=("X", "Y")
    )
    parser.add_argument(
        "--syndrome-bytes",
        type=int,
        help="Maximum retained streaming syndrome bytes per batch",
    )
    parser.add_argument(
        "--topology", type=Path, help="JSON with tile_links and/or couplings"
    )
    args = parser.parse_args()
    topology = (
        json.loads(args.topology.read_text(encoding="utf-8")) if args.topology else {}
    )
    if (
        not isinstance(topology, dict)
        or (args.topology and not topology)
        or set(topology) - {"tile_links", "couplings"}
        or any(not isinstance(value, list) for value in topology.values())
    ):
        parser.error("expected tile_links and/or couplings arrays")
    path = args.ir or args.plan
    if path:
        data = json.loads(path.read_text(encoding="utf-8"))
        source = CircuitIR.from_dict(data["source"] if args.plan else data)
    else:
        source = fq.Circuit(2).h(0).x(1).cx(0, 1).t(1).s(0).tdg(0).cx(1, 0).to_ir()
    print(
        json.dumps(
            run(
                source,
                distance=args.distance,
                noise=args.noise,
                shots=args.shots,
                seed=args.seed,
                factories=args.factories,
                factory_distance=args.factory_distance,
                wait_noise=not args.no_wait_noise,
                export=args.export,
                syndrome_bytes=args.syndrome_bytes,
                tile_links=topology.get("tile_links"),
                couplings=topology.get("couplings"),
                window=args.window,
                commit=args.commit,
                feedback_cycles=args.feedback_cycles,
                route=args.route,
                swap_error=args.swap_error,
                blocked=tuple((x, y) for x, y in args.blocked),
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
