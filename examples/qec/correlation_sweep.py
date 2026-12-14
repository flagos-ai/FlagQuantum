"""Re-run the device grid with learned joint faults and exact references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from examples.qec.device_sweep import SNAPSHOT, device_grid
from flagquantum.runtime.correlation_benchmark import evaluate_correlations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    snapshot = json.loads(args.snapshot.read_text())
    grid = device_grid()
    for i, (distance, burst, independent, base) in enumerate(grid):
        result = evaluate_correlations(
            snapshot,
            distance,
            burst=burst,
            independent=independent,
            seed=base + 4 * (i // 3),
            cells=len(grid),
        )
        if args.save:
            torch.save(
                {
                    "model": result.model.state_dict(),
                    "dem": result.dem_text,
                    "circuit": result.circuit,
                    "report": result.report,
                },
                args.save / f"cell-{i:02d}.pt",
            )
        print(json.dumps(result.report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
