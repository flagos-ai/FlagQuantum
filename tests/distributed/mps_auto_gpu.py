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

    gpu = device.type == "cuda"
    original = forward._forward_svd_policy
    import flagquantum.simulation.mps.factorization as factor

    solve = factor._gram_eigh_projected_svd
    eigh = torch.linalg.eigh

    def separate(a):
        parts = [eigh(t) for t in a.unbind()]
        return tuple(torch.stack([part[i] for part in parts]) for i in range(2))

    def packed(a):
        vals, vecs = eigh(a)
        return vals, vecs.contiguous()

    def split(a, **kw):
        if a.shape[0] == 1:
            return solve(a, **kw)
        kw["statistics"] = None
        parts = [solve(t.unsqueeze(0), **kw) for t in a.unbind()]
        return tuple(torch.cat([part[i] for part in parts]) for i in range(3))

    for n in (256, 512, 1024):
        if rank == 0:
            raw = torch.randn(2, n, n, device=device, dtype=torch.complex128)
            gram = raw @ raw.mH
            for tag, fn in [("full", eigh), ("separate", separate), ("packed", packed)]:
                vals, v = fn(gram)
                basis = torch.flip(v, (-1,))[..., : n // 2]
                out = basis.to(torch.complex64).contiguous()

                def err(t):
                    return (
                        (t.mH @ t - torch.eye(t.shape[-1], device=device))
                        .abs()
                        .amax((-2, -1))
                        .tolist()
                    )

                print(
                    "MPS_BASIS",
                    n,
                    tag,
                    err(v),
                    err(basis),
                    err(out),
                    v.stride(),
                    flush=True,
                )
        dist.barrier()
    for n, depth, cap, batch in (
        [
            (16, 9, 128, 4),
            (18, 10, 256, 2),
            (18, 10, 256, 4),
            (20, 11, 512, 2),
            (20, 11, 512, 4),
        ]
        if gpu
        else [(16, 9, 128, 2), (16, 9, 128, 4)]
    ):
        circuit = Circuit(n, bsz=batch, device=device, dtype=torch.complex64)
        rng = random.Random(407)
        for _ in range(depth):
            for q in range(n):
                circuit.rx(
                    q,
                    torch.tensor(
                        [rng.uniform(-1.5, 1.5) for _ in range(batch)], device=device
                    ),
                )
                circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
            for q in range(n - 1):
                circuit.rzz(
                    q,
                    q + 1,
                    torch.tensor(
                        [rng.uniform(1.1, 2.0) for _ in range(batch)], device=device
                    ),
                )
        ir = circuit.to_ir()
        modes = (
            ("direct", "ordered", "parallel", "packed", "separate")
            if gpu
            else ("direct", "shared_direct")
        )
        samples = {m: [] for m in modes}
        states = {}
        stats = {}
        w = world
        group = None
        for i in range(6 if gpu else 2):
            for m in (modes if i % 2 == 0 else modes[::-1]):
                dist.barrier()
                driver = "gesvd" if m == "direct" else "auto"
                torch.linalg.eigh = (
                    packed if m == "packed" else (separate if m == "separate" else eigh)
                )
                factor._gram_eigh_projected_svd = (
                    split if m in ("ordered", "parallel") else solve
                )
                forward._forward_svd_policy = lambda *a, **kw: (driver, False)
                policy = (
                    forward.FactorizationWorkspacePolicy(svd_driver=driver)
                    if m in ("direct", "ordered")
                    else None
                )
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
                    factorization_workspace_policy=policy,
                )
                if gpu:
                    torch.cuda.synchronize(device)
                ms = (time.perf_counter() - t) * 1000
                peak = torch.cuda.max_memory_allocated(device) if gpu else 0
                latency = torch.tensor(ms, device=device, dtype=torch.float64)
                dist.all_reduce(latency, op=dist.ReduceOp.MAX, group=group)
                if i >= (2 if gpu else 0):
                    samples[m].append(latency.item())
                if i == (5 if gpu else 1):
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

            print(
                "MPS_BATCH_SPLIT "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "cpu",
                        torch=str(torch.__version__),
                        n=n,
                        depth=depth,
                        cap=cap,
                        batch=batch,
                        stats=stats,
                        infidelity={m: loss("direct", m) for m in modes[1:]},
                        same_solver=loss("ordered", "parallel") if gpu else [],
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()
    forward._forward_svd_policy = original
    torch.linalg.eigh = eigh
    factor._gram_eigh_projected_svd = solve
