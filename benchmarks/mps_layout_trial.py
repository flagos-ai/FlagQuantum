"""Paired exact-layout trials for one circuit split over torchrun workers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from benchmarks.mps_forward_parity import ROUTING_CASES, SUITE
from benchmarks.mps_sharded_forward import measure
from flagquantum.runtime.executors.mps.schedule import _reuse_forward_schedule

CASES = (SUITE[3], *ROUTING_CASES)
ORDER = (False, True, True, False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--compare-reverse", action="store_true")
    args = parser.parse_args()
    if args.repeats < 5:
        parser.error("Expected at least five repetitions")
    for key in list(os.environ):
        if key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_")):
            del os.environ[key]
    os.environ.update(FQ_MPS_PLANNED_EXCHANGE="1", FQ_MPS_CYCLE_RANK="1")
    torch.set_num_threads(1)
    cpu = args.device == "cpu"
    if cpu:
        device = torch.device("cpu")
        os.environ["FQ_MPS_CPU_DOUBLE_SVD"] = "1"
    else:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group("gloo" if cpu else "nccl")
    try:
        if dist.get_world_size() < 2 or dist.get_world_size() > 8:
            raise ValueError("Expected two through eight shard owners")
        path = args.directory
        if not dist.get_rank():
            path.mkdir(parents=True, exist_ok=False)
        for case in CASES:
            for i, layout in enumerate(ORDER):
                with _reuse_forward_schedule():
                    row = measure(
                        case,
                        device,
                        args.repeats,
                        layout=args.compare_reverse or layout,
                        reverse_layout=args.compare_reverse and layout,
                        frozen_inputs=True,
                        balanced_reference=True,
                        validation_sites=path / str(i),
                        inward=True,
                        stream_ordered=not cpu,
                        check_cuquantum=not cpu,
                    )
                if row is not None:
                    with (path / "rows.jsonl").open("a", encoding="utf-8") as out:
                        out.write(json.dumps(row, allow_nan=False) + "\n")
                    print(case.name, i, row["passed"], row["median_ms"], flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
