"""Sweep synthetic Twin memory experiments on CPU, emitting JSON lines."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch

from examples.qec.twin_predecoder import synthetic_twin
from flagquantum.qec import RepetitionCode, RotatedSurfaceCode
from flagquantum.runtime.logical_benchmark import compare_logical_decoders


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--round-us", type=float, nargs="+", default=[1.0, 2.0])
    parser.add_argument("--steps", type=int, nargs="+", default=[25, 150])
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--validation-shots", type=int, default=512)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    grid = list(
        itertools.product(
            (RepetitionCode, RotatedSurfaceCode),
            args.distances,
            args.round_us,
            args.steps,
        )
    )
    for index, (family, distance, duration, steps) in enumerate(grid):
        code = family(distance)
        twin = synthetic_twin(code.num_data_qubits + code.num_ancilla_qubits)
        result = compare_logical_decoders(
            twin,
            code,
            round_seconds=duration * 1e-6,
            steps=steps,
            shots=args.shots,
            validation_shots=args.validation_shots,
            cells=len(grid),
            seed=args.seed + 4 * (index // len(args.steps)),
        )
        if args.save:
            torch.save(
                {
                    "local": result.local.state_dict(),
                    "graph": result.graph.state_dict(),
                    "dem": result.local.dem_text,
                    "report": result.report,
                },
                args.save / f"cell-{index:02d}.pt",
            )
        print(json.dumps(result.report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
