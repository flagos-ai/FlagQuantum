"""Run independent training and paired evaluation streams per code and seed."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch

from examples.qec.twin_predecoder import synthetic_twin
from flagquantum.qec import RepetitionCode, RotatedSurfaceCode
from flagquantum.runtime.hybrid_benchmark import evaluate_hybrid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 401, 701])
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--validation-shots", type=int, default=1536)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--save", type=Path)
    parser.add_argument(
        "--index", type=int, help="Run one indexed cell with full grid correction"
    )
    args = parser.parse_args()
    if any(abs(a - b) < 16 for a, b in itertools.combinations(args.seeds, 2)):
        parser.error("seed blocks must be at least 16 apart")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    grid = list(
        itertools.product(args.seeds, (RepetitionCode, RotatedSurfaceCode), (3, 5))
    )
    if args.index is not None and not 0 <= args.index < len(grid):
        parser.error("index outside grid")
    for index, (seed, family, distance) in enumerate(grid):
        if args.index is not None and args.index != index:
            continue
        code = family(distance)
        twin = synthetic_twin(code.num_data_qubits + code.num_ancilla_qubits)
        result = evaluate_hybrid(
            twin,
            code,
            seed=seed + 4 * (index % 4),
            steps=args.steps,
            shots=args.shots,
            validation_shots=args.validation_shots,
            cells=len(grid),
        )
        if args.save:
            graph = result.matcher.model
            torch.save(
                {
                    "dem": graph.dem_text,
                    "graph": graph.state_dict(),
                    "report": result.report,
                },
                args.save / f"cell-{index:02d}.pt",
            )
        print(json.dumps(result.report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
