"""Bounded one-device sparse timing probe for the scheduled workflow."""

from __future__ import annotations

import json
import sys

from flagquantum.runtime._placement_policy import PROBE_SHOTS, Workload
from flagquantum.runtime.distributed import init_torch_distributed
from flagquantum.runtime.unified import SparsePlan, prepare_sparse


def main() -> None:
    specs = json.loads(sys.argv[1])
    ctx = init_torch_distributed(device="cuda")
    if ctx.world_size != 1 or len(specs) != 2:
        raise ValueError("a paired probe requires two plans on one GPU")
    runs = [
        prepare_sparse(SparsePlan(**vars(Workload(**spec)), shots=PROBE_SHOTS))
        for spec in specs
    ]
    pairs = []
    for trial in range(5):
        values = [0.0, 0.0]
        for i in ((0, 1) if trial % 2 else (1, 0)):
            report = runs[i](ctx)
            for basis in ("x", "z"):
                row = report["bases"][basis]["placements"][0]
                if row["shots"] != PROBE_SHOTS:
                    raise ValueError("partial probe")
                values[i] += row["sampling_seconds"] + row["decode_seconds"]
        if trial:
            pairs.append(values)
    print(json.dumps(pairs, allow_nan=False))


if __name__ == "__main__":
    main()
