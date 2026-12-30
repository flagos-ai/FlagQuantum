"""Compare the prior dense split with the default on two GPUs."""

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
    acc = torch.ones(1, 1, dtype=torch.complex128, device=x[0].device)
    for a, b in zip(x, y, strict=True):
        z = (acc @ b.flatten(1)).reshape(acc.shape[0] * 2, -1)
        acc = a.flatten(0, 1).mH @ z
    return acc.item()


@torch.no_grad()
def compare(device):
    rank, world = dist.get_rank(), dist.get_world_size()

    gpu = device.type == "cuda"
    batch = 1
    current = forward._advance_right_tail

    def previous(*args):
        start = max(args[1][args[2]].wires)
        if args[3][start : start + 3] == [args[0].config.max_bond] * 3:
            return
        current(*args)

    for n, depth, cap in [
        (16, 16, 64),
        (18, 16, 128),
        (20, 16, 256),
        (22, 16, 512),
        (32, 12, 128),
    ]:
        circuit = Circuit(n, device=device, dtype=torch.complex64)
        rng = random.Random(407)
        for layer in range(depth):
            for q in range(n):
                circuit.rx(q, torch.tensor(rng.uniform(-1.5, 1.5), device=device))
                circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
            for q in range(n - 1):
                gate = (
                    circuit.rzz
                    if n > 0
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
        for i in range(7):
            for m in (modes if i % 2 == 0 else modes[::-1]):
                dist.barrier()
                forward._advance_right_tail = previous if m == "direct" else current
                reset_mps_gram_eigh_stats()
                if gpu:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    initial = torch.cuda.memory_allocated(device)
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
                peak = torch.cuda.max_memory_allocated(device) - initial if gpu else 0
                latency = torch.tensor(ms, device=device, dtype=torch.float64)
                dist.all_reduce(latency, op=dist.ReduceOp.MAX, group=group)
                if i >= 1:
                    samples[m].append(latency.item())
                if i == 6:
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
                            a.to(device=device, dtype=torch.complex128)
                            for a in state.tensors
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

            assert all(max(loss(modes[0], m)) < 1e-5 for m in modes[1:])
            assert stats["default"]["residual"] < 1e-4
            counts = stats["default"]["peak_messages_bytes_selected_fallback"]
            assert all(r[3] > 0 and r[4] == 0 for r in counts)
            assert (
                abs(stats["default"]["discarded"] - stats["direct"]["discarded"]) < 1e-4
            )
            print(
                "MPS_TAILCHAIN "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "cpu",
                        torch=str(torch.__version__),
                        n=n,
                        depth=depth,
                        cap=cap,
                        stats=stats,
                        infidelity={m: loss(modes[0], m) for m in modes[1:]},
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()
    forward._advance_right_tail = current
