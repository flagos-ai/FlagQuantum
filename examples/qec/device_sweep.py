"""Run the Pittsburgh historical snapshot and an explicit correlated stress test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from flagquantum.qec.execution.device_memory import device_memory
from flagquantum.runtime.device_benchmark import evaluate_device

SNAPSHOT = Path(__file__).with_name("pittsburgh_chain.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--shots", type=int, default=8192)
    parser.add_argument("--validation-shots", type=int, default=2048)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    snapshot = json.loads(args.snapshot.read_text())
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    grid = device_grid()
    for i, (distance, burst, independent, base) in enumerate(grid):
        result = evaluate_device(
            snapshot,
            distance,
            burst=burst,
            independent=independent,
            seed=base + 4 * (i // 3),
            steps=args.steps,
            validation_shots=args.validation_shots,
            shots=args.shots,
            cells=len(grid),
        )
        if args.save:
            model = result.matcher.model
            circuit = device_memory(
                snapshot, distance, burst=burst, independent=independent
            ).experiment
            torch.save(
                {
                    "graph": model.state_dict(),
                    "dem": model.dem_text,
                    "circuit": circuit,
                    "report": result.report,
                },
                args.save / f"cell-{i:02d}.pt",
            )
        print(json.dumps(result.report, allow_nan=False), flush=True)


def device_grid() -> list[tuple[int, float, bool, int]]:
    """Return the fixed Phase 9 cells in checkpoint order."""
    return [
        (distance, burst, independent, base)
        for distance, burst, independent in (
            (3, 0.0, False),
            (3, 0.01, False),
            (5, 0.0, False),
            (5, 0.01, False),
            (3, 0.01, True),
            (5, 0.01, True),
        )
        for base in (1200, 2200, 3200)
    ]


if __name__ == "__main__":
    main()
