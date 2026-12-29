"""Validation-only comparison of fixed-cap diagnostics in the same workers."""

from __future__ import annotations

import itertools
import json
import os
import statistics
import time
from contextlib import nullcontext
from unittest.mock import patch

import torch
import torch.distributed as dist

from flagquantum.circuit import Circuit
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward,
)
from flagquantum.simulation.mps import factorization, svd_dispatch


def measure(device: torch.device, n: int, depth: int, cap: int) -> None:
    circuit = Circuit(n, device=device, dtype=torch.complex64)
    for layer in range(depth):
        for q in range(n):
            circuit.ry(q, 0.11 * (q + 1))
        for q in range(n - 1):
            circuit.rxx(q, q + 1, 0.29 + layer * 0.071)
    ir = circuit.to_ir()
    gpu = device.type == "cuda"
    names = ("separate", "combined", "triton") if gpu else ("separate", "combined")
    times: dict[str, list[float]] = {name: [] for name in names}
    peaks = dict.fromkeys(names, 0.0)
    widths: list[int] = []
    reference = None
    for iteration, order in enumerate(list(itertools.permutations(names)) * 3):
        for name in order:
            conventional = (
                patch.object(
                    factorization,
                    "_single_split_validator",
                    svd_dispatch._svd_validator,
                )
                if name == "separate"
                else nullcontext()
            )
            env = (
                patch.dict(os.environ, {"FQ_MPS_SVD_STATS": "1"})
                if name == "triton"
                else nullcontext()
            )
            with conventional, env:
                if gpu:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                dist.barrier()
                start = time.perf_counter()
                result = execute_torch_distributed_mps_forward(
                    ir, device=device, dtype=torch.complex64, max_bond=cap
                )
                if gpu:
                    torch.cuda.synchronize(device)
                elapsed = (time.perf_counter() - start) * 1000.0
                obs = torch.tensor(
                    [elapsed, torch.cuda.max_memory_allocated(device) if gpu else 0],
                    device=device,
                    dtype=torch.float64,
                )
                dist.all_reduce(obs, op=dist.ReduceOp.MAX)
                if iteration >= len(list(itertools.permutations(names))):
                    times[name].append(obs[0].item())
                    peaks[name] = max(peaks[name], obs[1].item())
            if reference is None:
                reference = result
                widths = [
                    r["original_rank"]
                    for r in reference.truncation_records
                    if r["discarded_weight"] > 0
                ]
                assert widths
            assert reference.partition_history == result.partition_history
            assert reference.bond_dimensions == result.bond_dimensions
            for site, tensor in result.shard_state.local_tensors.items():
                torch.testing.assert_close(
                    tensor, reference.shard_state.local_tensors[site], rtol=0, atol=0
                )
            for x, y in zip(
                reference.truncation_records, result.truncation_records, strict=True
            ):
                assert x["rank"] == y["rank"]
                assert (
                    abs(x["discarded_weight"] - y["discarded_weight"])
                    <= 1e-12 + 3e-6 * x["discarded_weight"]
                )
            del result
    assert reference is not None
    summary = reference.summary()
    if gpu:
        assert svd_dispatch._stats_launcher.cache_info().hits > 0
    if dist.get_rank() == 0:
        print(
            "MPS_TRUNCATION_PAIR "
            + json.dumps(
                dict(
                    torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(device) if gpu else "cpu",
                    sites=n,
                    depth=depth,
                    cap=cap,
                    samples_ms=times,
                    median_ms={k: statistics.median(v) for k, v in times.items()},
                    peak_bytes=peaks,
                    svd_count=len(widths),
                    largest_width=max(widths),
                    world_size=dist.get_world_size(),
                    local_world_size=int(os.environ["LOCAL_WORLD_SIZE"]),
                    node_count=1,
                    rank_ownership=reference.shard_state.ownership,
                    communication_messages=summary["communication_messages"],
                    rank_tensor_bytes=reference.rank_tensor_bytes,
                    distribution_semantics=summary["distribution_semantics"],
                    scalability_claim_allowed=False,
                    blockers=["single node paired development measurement"],
                ),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    gpu = torch.cuda.is_available()
    device = (
        torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        if gpu
        else torch.device("cpu")
    )
    if gpu:
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if gpu else "gloo")
    try:
        assert dist.get_world_size() == 2
        for key in tuple(os.environ):
            if key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_")):
                del os.environ[key]
        with torch.no_grad():
            for case in ((32, 6, 16), (16, 7, 48), (24, 9, 96)):
                measure(device, *case)
    finally:
        dist.destroy_process_group()
