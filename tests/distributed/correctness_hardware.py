"""Torchrun correctness lane for 1/2/4-8 local GPUs."""

from __future__ import annotations

import json
import os
from typing import Any

import torch
import torch.distributed as dist


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; a skip is not correctness evidence")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.device_count() < world:
        raise SystemExit(
            f"required {world} visible GPUs, found {torch.cuda.device_count()}"
        )
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        shard = torch.tensor([float(rank + 1)], device=f"cuda:{local_rank}")
        reduced = shard.clone()
        if world > 1:
            dist.all_reduce(reduced)
        expected = world * (world + 1) / 2
        torch.testing.assert_close(
            reduced, torch.tensor([expected], device=reduced.device)
        )
        payload: dict[str, Any] = {
            "world_size": world,
            "rank": rank,
            "device": str(reduced.device),
            "rank_owned_value": float(shard.item()),
            "collective_value": float(reduced.item()),
            "distribution_semantics": (
                "sharded_across_ranks" if world > 1 else "single_device_fast_path"
            ),
            "cleanup_verified": False,
        }
        if world >= 2:
            # torchrun invokes this file directly. Benchmarks live in the checkout.
            import sys
            from pathlib import Path

            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            try:
                from benchmarks.runners.tn.default_distributed_training import (
                    measure_default_training,
                )

                if world == 2:
                    from benchmarks.runners.tn.distributed_autograd import (
                        measure_distributed_autograd,
                    )
                    from benchmarks.runners.tn.distributed_graph_training import (
                        measure_distributed_training,
                    )
                    from benchmarks.runners.tn.slice_comparison import measure_slices
                    from benchmarks.runners.tn.slice_placement import (
                        measure_slice_placement,
                    )
            finally:
                sys.path.pop(0)
            if world > 2:
                payload["tn_ring_14"] = measure_default_training(
                    reduced.device, qubits=14, layers=6
                )
            else:
                payload["tn_training"] = measure_distributed_training(reduced.device)
                payload["tn_slices"] = measure_slices(reduced.device, distributed=True)
                payload["tn_default_training"] = measure_default_training(
                    reduced.device
                )
                payload["tn_ring_14"] = measure_default_training(
                    reduced.device, qubits=14, layers=6
                )
                # The original default chose the first two internal bonds.
                payload["tn_ring_14_pinned"] = measure_default_training(
                    reduced.device, qubits=14, layers=6, sliced_labels=(15, 16)
                )
                payload["tn_ring_16"] = measure_default_training(
                    reduced.device, qubits=16, layers=6
                )
                payload["tn_ring_14_rx"] = measure_default_training(
                    reduced.device, qubits=14, layers=6, rx_readout=True
                )
                for case in ("tn_ring_14", "tn_ring_16", "tn_ring_14_rx"):
                    payload[case + "_autograd"] = measure_distributed_autograd(
                        reduced.device, payload[case]
                    )
                # Exercise one local slice per rank on two-device runners.
                payload["tn_single_slice"] = measure_default_training(
                    reduced.device, qubits=14, layers=6, slice_count=1
                )
                for case in ("tn_ring_14", "tn_ring_16", "tn_ring_14_rx"):
                    payload[case + "_placement"] = measure_slice_placement(
                        reduced.device, payload[case]
                    )
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()
    payload["cleanup_verified"] = not dist.is_initialized()
    print(json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
