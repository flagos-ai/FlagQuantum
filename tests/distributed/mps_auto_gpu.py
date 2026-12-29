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


from flagquantum.runtime.executors.mps import distribution as exchange
from flagquantum.simulation.mps.parity import (
    parity_blocks,
    factor_sector,
    merge_sectors,
)


def serial(state, instruction, matrix, transport, right_work):
    left, right = sorted(instruction.wires)
    sites = state.local_tensors
    if state.rank == 1:
        ref = sites[right]
        transport.send(ref, dst=0)
        if right_work is not None:
            right_work()
        sites[right] = transport.receive(src=0, reference=ref)
        return 2, ref.nbytes + sites[right].nbytes, None
    peer = transport.receive(src=1, reference=sites[left])
    order = transport.parity_order
    blocks = parity_blocks(sites[left], peer, matrix, order, reverse=False)
    assert blocks is not None
    u, s, v, driver = factor_sector(blocks[0], state.config.svd_driver)
    a, t, b, _ = factor_sector(blocks[1], state.config.svd_driver)
    sites[left], vals = merge_sectors(u, a, s, t, order, left=True)
    sites[right], _ = merge_sectors(v, b, s, t, order, left=False)
    out = sites.pop(right)
    k = transport.cap
    weight, gap = torch.stack((vals[k:].square().sum(), vals[k - 1] - vals[k])).tolist()
    info = dict(
        bond=left,
        source="rank_boundary_gate",
        method="svd",
        rank=k,
        original_rank=2 * k,
        gradient_method="none",
        discarded_weight=weight,
        singular_value_gap=gap,
        svd_driver=driver,
    )
    transport.send(out, dst=1)
    return 2, peer.nbytes + out.nbytes, info


@torch.no_grad()
def compare(device):
    rank, world = dist.get_rank(), dist.get_world_size()

    gpu = device.type == "cuda"
    batch = 1
    original_split = exchange._parity_boundary
    orig = forward.parity_order
    for n, depth, cap, parity in [
        (16, 11, 128, True),
        (18, 12, 256, True),
        (20, 13, 512, True),
        (16, 11, 128, False),
        (18, 12, 256, False),
        (20, 13, 512, False),
        (22, 12, 1024, True),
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
                    (circuit.rxx if layer % 2 == 0 else circuit.ryy)
                    if parity
                    else circuit.rzz
                )
                if parity and (layer + q) % 5 == 0 and layer > 1:
                    gate = circuit.rzz
                gate(q, q + 1, torch.tensor(rng.uniform(1.1, 2.0), device=device))
        ir = circuit.to_ir()
        modes = (
            ("direct", "ordered", "serial", "parallel")
            if parity
            else ("direct", "parallel")
        )
        samples = {m: [] for m in modes}
        states = {}
        stats = {}
        w = world
        group = None
        for i in range(6 if gpu else 2):
            for m in (modes if i % 2 == 0 else modes[::-1]):
                dist.barrier()
                driver = "auto" if gpu and cap <= 512 else "gesvd"
                exchange._parity_boundary = serial if m == "serial" else original_split
                policy = (
                    forward.FactorizationWorkspacePolicy(svd_driver=driver)
                    if m == "direct"
                    else None
                )
                forward.parity_order = (lambda *args: None) if m == "ordered" else orig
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

            assert max(loss("direct", "parallel")) < 1e-7
            assert stats["parallel"]["residual"] < 1e-4
            print(
                "MPS_SECTOR "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "cpu",
                        torch=str(torch.__version__),
                        n=n,
                        depth=depth,
                        cap=cap,
                        parity=parity,
                        stats=stats,
                        infidelity={m: loss("direct", m) for m in modes[1:]},
                        same_solver=loss("ordered", "parallel") if parity else [],
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()
    forward.parity_order = orig
    exchange._parity_boundary = original_split
