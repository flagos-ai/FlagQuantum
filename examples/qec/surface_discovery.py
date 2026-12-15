"""Search for a hidden X pair and evaluate a bounded tensor train."""

import argparse
import json

from examples.qec.twin_predecoder import synthetic_twin
from flagquantum.runtime.distributed import (
    destroy_torch_distributed,
    init_torch_distributed,
)
from flagquantum.runtime.surface_benchmark import surface_study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--shots", type=int, default=1000000)
    parser.add_argument("--training", type=int, default=50000)
    parser.add_argument("--validation", type=int, default=50000)
    parser.add_argument("--bond", type=int, default=24)
    args = parser.parse_args()
    context = init_torch_distributed(device=args.device, timeout_seconds=180)
    try:
        twin = synthetic_twin(97)
        for seed, burst in [(8100, 0.02), (9100, 0.0)]:
            report = surface_study(
                twin,
                context=context,
                seed=seed,
                burst=burst,
                shots=args.shots,
                training=args.training,
                validation=args.validation,
                bond=args.bond,
            )
            if context.rank == 0:
                print(json.dumps(report, allow_nan=False), flush=True)
    finally:
        if context.initialized_by_flagquantum:
            destroy_torch_distributed()


if __name__ == "__main__":
    main()
