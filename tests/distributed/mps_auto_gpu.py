"""Compare a singleton subgroup and the full sharded process group."""

import json
import random
import statistics
import time

import torch
import torch.distributed as dist

from flagquantum.circuit import Circuit
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward as execute,
)
from flagquantum.runtime.executors.mps.forward import gather_mps_for_validation
from flagquantum.simulation.mps.factorization import (
    mps_gram_eigh_stats,
    reset_mps_gram_eigh_stats,
)


def inner(x, y):
    acc = torch.ones(1, 1, dtype=torch.complex128)
    for a, b in zip(x, y, strict=True):
        z = (acc @ b.flatten(1)).reshape(acc.shape[0] * 2, -1)
        acc = a.flatten(0, 1).mH @ z
    return acc.item()


@torch.no_grad()
def compare(device):
    rank, world = dist.get_rank(), dist.get_world_size()
    single = dist.new_group([0])
    gpu = device.type == "cuda"
    for n, depth, cap in [
        (32, 6, 16),
        (64, 7, 32),
        (32, 9, 128),
        (20, 13, 256),
        (20, 13, 512),
    ]:
        if not gpu and cap > 128:
            continue
        circuit = Circuit(n, device=device, dtype=torch.complex64)
        rng = random.Random(407)
        for _ in range(depth):
            for q in range(n):
                circuit.rx(q, torch.tensor(rng.uniform(-1.5, 1.5), device=device))
                circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
            for q in range(n - 1):
                circuit.rzz(
                    q, q + 1, torch.tensor(rng.uniform(1.1, 2.0), device=device)
                )
        ir = circuit.to_ir()
        samples = {1: [], world: []}
        states = {}
        stats = {}
        for i in range(8):
            for w in ((1, world) if i % 2 == 0 else (world, 1)):
                dist.barrier()
                if rank >= w:
                    continue
                group = single if w == 1 else None
                reset_mps_gram_eigh_stats()
                if gpu:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                t = time.perf_counter()
                r = execute(
                    ir,
                    device=device,
                    dtype=torch.complex64,
                    max_bond=cap,
                    canonical_truncation=True,
                    process_group=group,
                )
                if gpu:
                    torch.cuda.synchronize(device)
                ms = (time.perf_counter() - t) * 1000
                peak = torch.cuda.max_memory_allocated(device) if gpu else 0
                latency = torch.tensor(ms, device=device, dtype=torch.float64)
                dist.all_reduce(latency, op=dist.ReduceOp.MAX, group=group)
                if i >= 2:
                    samples[w].append(latency.item())
                if i == 7:
                    s = r.summary()
                    counts = mps_gram_eigh_stats()
                    row = torch.tensor(
                        [
                            peak,
                            s["communication_messages"],
                            s["communication_bytes"],
                            counts["selected_fp64"],
                            counts["fallbacks"],
                        ],
                        device=device,
                    )
                    traffic = [torch.empty_like(row) for _ in range(w)]
                    dist.all_gather(traffic, row, group=group)
                    state = gather_mps_for_validation(r)
                    if not rank:
                        states[w] = [
                            a[0].cpu().to(torch.complex128) for a in state.tensors
                        ]
                        stats[w] = dict(
                            world_size=w,
                            local_world_size=w,
                            node_count=1,
                            distribution_semantics=s["distribution_semantics"],
                            rank_ownership=r.shard_state.ownership,
                            rank_tensor_bytes=r.rank_tensor_bytes,
                            peak_messages_bytes_selected_fallback=[
                                a.tolist() for a in traffic
                            ],
                            median_ms=statistics.median(samples[w]),
                            samples_ms=samples[w],
                            alignment_steps=r.alignment_steps,
                            scalability_claim_allowed=False,
                            blockers=["single-host development comparison"],
                        )
                    del state
                del r
        if not rank:
            a, b = states[1], states[world]
            loss = 1 - abs(inner(a, b)) ** 2 / (inner(a, a).real * inner(b, b).real)
            print(
                "MPS_STRONG "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "cpu",
                        torch=str(torch.__version__),
                        n=n,
                        depth=depth,
                        cap=cap,
                        stats=stats,
                        infidelity=loss,
                        speedup=stats[1]["median_ms"] / stats[world]["median_ms"],
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()
    if not rank:
        dist.destroy_process_group(single)


if __name__ == "__main__":
    dist.init_process_group("gloo")
    try:
        compare(torch.device("cpu"))
    finally:
        dist.destroy_process_group()
