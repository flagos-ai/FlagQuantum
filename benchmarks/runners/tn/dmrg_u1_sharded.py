"""Measure a single logical Heisenberg sweep workload under torchrun."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from benchmarks.runners.tn.dmrg_u1_window import measure_sweeps
from benchmarks.src.flagquantum_benchmarks.contract import write_json_atomic


def _heartbeat(done: threading.Event, rank: int, cuda: bool) -> None:
    """Report per-rank allocator activity during large sweep benchmarks."""
    start = time.monotonic()
    while not done.wait(20):
        allocated = torch.cuda.memory_allocated(rank) if cuda else None
        peak = torch.cuda.max_memory_allocated(rank) if cuda else None
        print(
            f"rank={rank} phase=sweeps elapsed={time.monotonic()-start:.1f}s allocated={allocated} peak={peak}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--precision", choices=("complex128", "float64"), default="complex128"
    )
    parser.add_argument(
        "--svd-driver", choices=("gesvd", "gram_eigh_fp64"), default="gesvd"
    )
    parser.add_argument("--bond", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--krylov-dim", type=int, default=8)
    parser.add_argument("--sweeps", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    cuda = args.device == "cuda"
    if cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if cuda else "gloo",
        timeout=timedelta(seconds=180),
        device_id=torch.device("cuda", rank) if cuda else None,
    )
    try:
        size = dist.get_world_size()
        if int(os.environ["LOCAL_WORLD_SIZE"]) != size:
            raise ValueError("Launch on one node.")
        dist.barrier()
        print(
            f"rank={rank} phase=sweeps bond={args.bond} world_size={size}", flush=True
        )
        done = threading.Event()
        monitor = threading.Thread(
            target=_heartbeat, args=(done, rank, cuda), daemon=True
        )
        monitor.start()
        try:
            result = measure_sweeps(
                args.bond,
                args.device,
                args.iterations,
                args.sweeps,
                0,
                getattr(torch, args.precision),
                args.svd_driver,
                group=dist.group.WORLD if size > 1 else None,
                krylov_dim=args.krylov_dim,
            )
        finally:
            done.set()
            monitor.join()
        result.update(
            runner="dmrg_u1_sharded",
            schema="flagquantum.dmrg_u1_sharded.v1",
            world_size=size,
            rank=rank,
        )
        path = args.output / f"rank-{rank}.json"
        write_json_atomic(str(path), result)
        dist.barrier()
        for i in range(size):
            if i == rank:
                print(json.dumps(result, allow_nan=False), flush=True)
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
