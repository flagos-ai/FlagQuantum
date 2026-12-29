"""Compare a singleton subgroup and the full sharded process group."""

import json
import random
import statistics
import time
from collections import Counter

import torch
import torch.distributed as dist

from flagquantum.circuit import Circuit
from flagquantum.runtime.executors.mps import forward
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
    current = forward._TruncationSweep

    class DirectQR(current):
        def prepare(self, state, left, product=False, *, local_exact=False):
            return super().prepare(state, left, product, local_exact=False)

    for n, depth, cap in [
        (32, 6, 16),
        (32, 7, 32),
        (16, 9, 64),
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
        samples = {m: [] for m in ("qr", "identity", "single")}
        states = {}
        stats = {}
        for i in range(8):
            modes = ("qr", "identity", "single")
            for m in (modes if i % 2 == 0 else modes[::-1]):
                w = 1 if m == "single" else world
                forward._TruncationSweep = DirectQR if m == "qr" else current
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
                    samples[m].append(latency.item())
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
                        states[m] = [
                            a[0].cpu().to(torch.complex128) for a in state.tensors
                        ]
                        stats[m] = dict(
                            world_size=w,
                            local_world_size=w,
                            node_count=1,
                            distribution_semantics=s["distribution_semantics"],
                            rank_ownership=r.shard_state.ownership,
                            rank_tensor_bytes=r.rank_tensor_bytes,
                            peak_messages_bytes_selected_fallback=[
                                a.tolist() for a in traffic
                            ],
                            median_ms=statistics.median(samples[m]),
                            samples_ms=samples[m],
                            alignment_steps=r.alignment_steps,
                            methods=dict(
                                Counter(rec["method"] for rec in r.truncation_records)
                            ),
                            residual=r.canonicalization.residual,
                            scalability_claim_allowed=False,
                            blockers=["single-host development comparison"],
                        )
                    del state
                del r
        if not rank:
            a, b = states["qr"], states["identity"]
            c = states["single"]
            single_loss = 1 - abs(inner(c, b)) ** 2 / (
                inner(c, c).real * inner(b, b).real
            )
            loss = 1 - abs(inner(a, b)) ** 2 / (inner(a, a).real * inner(b, b).real)
            print(
                "MPS_IDENTITY "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "cpu",
                        torch=str(torch.__version__),
                        n=n,
                        depth=depth,
                        cap=cap,
                        stats=stats,
                        infidelity=loss,
                        speedup=stats["qr"]["median_ms"]
                        / stats["identity"]["median_ms"],
                        single_loss=single_loss,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()
    forward._TruncationSweep = current
    if not rank:
        dist.destroy_process_group(single)


if __name__ == "__main__":
    dist.init_process_group("gloo")
    try:
        compare(torch.device("cpu"))
    finally:
        dist.destroy_process_group()
