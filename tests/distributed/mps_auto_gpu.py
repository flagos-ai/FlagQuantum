"""Compare the prior dense split with the default on two GPUs."""

import json
from itertools import pairwise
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

    gpu = device.type == "cuda"
    batch = 1
    current = forward._balance_sweep_storage
    for n, depth, cap, parity in [
        (18, 12, 128, False),
        (20, 12, 128, False),
        (20, 12, 256, False),
        (22, 12, 256, False),
    ]:
        circuit = Circuit(n, device=device, dtype=torch.complex64)
        rng = random.Random(407)
        for layer in range(depth):
            for q in range(n):
                if parity:
                    circuit.rz(q, torch.tensor(rng.uniform(-3, 3), device=device))
                else:
                    circuit.rx(q, torch.tensor(rng.uniform(-1.5, 1.5), device=device))
                    circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
            for q in range(n - 1):
                gate = (
                    circuit.rzz
                    if depth == 12
                    else (circuit.rxx, circuit.ryy, circuit.rzz)[(q + layer) % 3]
                )
                gate(q, q + 1, torch.tensor(rng.uniform(1.1, 2.0), device=device))
        ir = circuit.to_ir()
        modes = ("direct", "default")
        samples = {m: [] for m in modes}
        states = {}
        stats = {}
        w = world
        group = None
        for i in range(5):
            for m in (modes if i % 2 == 0 else modes[::-1]):
                dist.barrier()
                forward._balance_sweep_storage = base if m == "direct" else current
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
                if i >= 1:
                    samples[m].append(latency.item())
                if i == 4:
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
                            a.cpu().to(torch.complex128) for a in state.tensors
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
                            gaps=[
                                rec.get("singular_value_gap")
                                for rec in r.truncation_records
                                if rec["method"] == "svd"
                            ],
                            losses=[
                                rec["discarded_weight"]
                                for rec in r.truncation_records
                                if rec["method"] == "svd"
                            ],
                            methods=dict(
                                Counter(rec["method"] for rec in r.truncation_records)
                            ),
                            residual=r.canonicalization.residual,
                            policy=r.instruction_schedule_policy,
                            shared=r.parity_boundary_splits,
                            discarded=sum(
                                a["discarded_weight"] for a in r.truncation_records
                            ),
                            alignment_messages=r.alignment_messages,
                            scalability_claim_allowed=False,
                            blockers=["single-host development comparison"],
                        )
                    del state
                del r
        if not rank:

            def loss(first, second):
                vals = []
                for index in range(batch):
                    a = [t[index] for t in states[first]]
                    b = [t[index] for t in states[second]]
                    vals.append(
                        1
                        - abs(inner(a, b)) ** 2 / (inner(a, a).real * inner(b, b).real)
                    )
                return vals

            assert all(max(loss(modes[0], m)) < 1e-7 for m in modes[1:])
            assert stats["default"]["residual"] < 1e-4
            assert max(stats["default"]["rank_tensor_bytes"]) <= max(
                stats["direct"]["rank_tensor_bytes"]
            )
            print(
                "MPS_MULTICUT "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "cpu",
                        torch=str(torch.__version__),
                        n=n,
                        depth=depth,
                        cap=cap,
                        parity=parity,
                        stats=stats,
                        infidelity={m: loss(modes[0], m) for m in modes[1:]},
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()
    forward._balance_sweep_storage = current


def base(
    ownership: tuple[tuple[int, ...], ...], cap: int
) -> tuple[tuple[int, ...], ...]:
    """Balance final tensor storage without moving cuts across tapered ends."""
    world = len(ownership)
    sites = ownership[-1][-1] + 1
    edge = (cap - 1).bit_length()
    if world <= 2 or edge == 0 or sites <= 2 * edge + 1:
        return ownership

    # Each complete sweep doubles interior bonds until the cap. The
    # physical ends bound bond i by 2**min(i, sites-i). A site weighs
    # the product of its two bonds up to a common physical dimension.
    prefix = [0]
    prev = 1
    for i in range(1, sites + 1):
        bond = min(cap, 1 << min(i, sites - i, edge))
        prefix.append(prefix[-1] + prev * bond)
        prev = bond

    cuts = [part[0] for part in ownership] + [sites]
    candidate = cuts.copy()
    # Only move cuts with saturated bonds on both sides, so each
    # crossing exchanges the same shapes throughout the sweeps.
    for rank, cut in enumerate(cuts[1:-1], 1):
        if edge < cut < sites - edge:
            target = (prefix[-1] * rank / world - prefix[edge]) / (cap * cap)
            candidate[rank] = min(sites - edge - 1, edge + max(1, round(target)))

    def largest(bounds: list[int]) -> int:
        return max(prefix[b] - prefix[a] for a, b in pairwise(bounds))

    if any(a >= b for a, b in pairwise(candidate)):
        return ownership
    if largest(candidate) >= largest(cuts):
        return ownership
    return tuple(tuple(range(a, b)) for a, b in pairwise(candidate))
