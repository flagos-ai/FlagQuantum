"""Compare a singleton subgroup and the full sharded process group."""

import json
import random
import statistics
import time
from collections import Counter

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
    original = torch.linalg.eigh

    def paired(a, *args, **kwargs):
        if a.ndim == 3 and a.shape[0] == 1:
            values, vectors = original(a.expand(2, -1, -1), *args, **kwargs)
            return values[:1], vectors[:1]
        return original(a, *args, **kwargs)

    for n, depth, cap in [(32, 5, 8), (32, 6, 16), (32, 7, 32), (16, 9, 64)]:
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
        samples = {m: [] for m in ("default", "paired", "single")}
        states = {}
        stats = {}
        for i in range(8):
            modes = ("default", "paired", "single")
            for m in (modes if i % 2 == 0 else modes[::-1]):
                w = 1 if m == "single" else world
                dist.barrier()
                if rank >= w:
                    continue
                group = single if w == 1 else None
                torch.linalg.eigh = original if m == "default" else paired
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
            a, b = states["default"], states["paired"]
            c = states["single"]
            single_loss = 1 - abs(inner(c, b)) ** 2 / (
                inner(c, c).real * inner(b, b).real
            )
            loss = 1 - abs(inner(a, b)) ** 2 / (inner(a, a).real * inner(b, b).real)
            print(
                "MPS_PAIR_EIGH "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "cpu",
                        torch=str(torch.__version__),
                        n=n,
                        depth=depth,
                        cap=cap,
                        stats=stats,
                        infidelity=loss,
                        speedup=stats["default"]["median_ms"]
                        / stats["paired"]["median_ms"],
                        single_loss=single_loss,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()
    torch.linalg.eigh = original
    compare_gram(device)
    if not rank:
        dist.destroy_process_group(single)


def compare_gram(device):
    """Time each phase and compare batched and singleton dispatch."""
    if dist.get_rank() == 0:
        for n in (16, 32, 64, 128, 256, 512, 1024, 2048):
            x = (
                torch.randn(
                    1,
                    n,
                    n,
                    device=device,
                    dtype=torch.complex64,
                    generator=torch.Generator(device=device).manual_seed(643),
                )
                / n
            )
            samples = {name: [] for name in ("form", "eigh", "paired", "project")}
            for i in range(12):
                torch.cuda.synchronize(device)

                def mark(name, t, i=i, samples=samples):
                    torch.cuda.synchronize(device)
                    if i >= 2:
                        samples[name].append((time.perf_counter() - t) * 1000)

                t = time.perf_counter()
                a = x.cdouble()
                gram = a @ a.mH
                mark("form", t)
                for mode in (("eigh", "paired") if i % 2 == 0 else ("paired", "eigh")):
                    t = time.perf_counter()
                    val, vec = torch.linalg.eigh(
                        gram if mode == "eigh" else gram.expand(2, -1, -1)
                    )
                    mark(mode, t)
                t = time.perf_counter()
                left = vec[:1, :, -n // 2 :].flip(-1)
                right = left.mH @ a
                factors = (
                    left.cfloat(),
                    right.cfloat(),
                    val[:1].flip(-1).clamp_min(0).sqrt().float(),
                )
                mark("project", t)
            print(
                "MPS_PHASE "
                + json.dumps(
                    dict(
                        n=n,
                        shape=list(factors[0].shape),
                        samples=samples,
                        device=torch.cuda.get_device_name(device),
                        scalability_claim_allowed=False,
                        blockers=["single-GPU phase timings"],
                    )
                ),
                flush=True,
            )
    dist.barrier()
