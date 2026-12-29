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
from flagquantum.simulation.mps.rank_local import _contract_pair_matrix


def split(state, instruction, matrix, *, transport, identity, right_work):
    k = transport.cap
    if 2 * min(transport.left_before[1], transport.before[3]) <= k:
        return exchange.apply_rank_boundary_gate(
            state,
            instruction,
            matrix,
            transport=transport,
            identity=identity,
            right_work=right_work,
        )
    left, right = instruction.wires
    sites = state.local_tensors
    first = state.rank == 0
    local = sites[left if first else right].contiguous()
    remote = local.new_empty(transport.before if first else transport.left_before)
    exchange._exchange_split_batch(
        local, remote, peer=1 - state.rank, first=first, process_group=None
    )
    if matrix is None:
        matrix = forward.instruction_matrix_for_mps(
            instruction, bsz=1, device=local.device, dtype=local.dtype
        )
    a, b = (local, remote) if first else (remote, local)
    x = _contract_pair_matrix(a, b, matrix, reverse=False)[0].to(torch.complex128)
    size = local.nbytes + remote.nbytes + 3 * k * k * 16
    if not first:
        small = (x[:k] @ x[:k].mH).contiguous()
        exchange._known_shape_p2p(small, peer=0, sending=True, process_group=None)
        u = x.new_empty((2 * k, k))
        with exchange._overlap_known_receive(u, 0, None):
            if right_work is not None:
                right_work()
        sites[right] = (u.mH @ x).to(local.dtype).reshape(transport.after)
        return 4, size, None
    small = x.new_empty((k, k))
    with exchange._overlap_known_receive(small, 1, None):
        gram = x.new_empty((2 * k, 2 * k))
        torch.mm(x[k:], x.mH, out=gram[k:])
    gram[:k, :k] = small
    ev, v = torch.linalg.eigh(gram)
    vals = ev.flip(0).clamp_min(0).sqrt().float()
    u = v[:, k:].flip(1).contiguous()
    exchange._known_shape_p2p(u, peer=1, sending=True, process_group=None)
    sites[left] = u.to(local.dtype).reshape(1, k, 2, k)
    driver = "gram_eigh_fp64"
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
    return 4, size, info


@torch.no_grad()
def compare(device):
    rank, world = dist.get_rank(), dist.get_world_size()

    gpu = device.type == "cuda"
    batch = 1
    prefetch = forward._prefetch_context
    original_gate = forward.apply_rank_boundary_gate

    def blocking(*args, **kw):
        kw["transport"].prefetch_update = False
        return original_gate(*args, **kw)

    for n, depth, cap, parity in [(22, 24, 1024, False)]:
        circuit = Circuit(n, device=device, dtype=torch.complex64)
        rng = random.Random(409)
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
        modes = ("serial", "parallel", "both", "split")
        samples = {m: [] for m in modes}
        states = {}
        stats = {}
        w = world
        group = None
        for i in range(5):
            for m in (modes if i % 2 == 0 else modes[::-1]):
                dist.barrier()
                driver = "auto" if gpu and cap <= 512 else "gesvd"
                forward.apply_rank_boundary_gate = dict(
                    serial=blocking,
                    parallel=original_gate,
                    both=original_gate,
                    split=split,
                )[m]
                forward._prefetch_context = (
                    prefetch if m == "both" else lambda *args: prefetch(None, *args[1:])
                )
                policy = (
                    forward.FactorizationWorkspacePolicy(svd_driver=driver)
                    if m == "direct"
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
            assert stats["parallel"]["residual"] < 1e-4
            print(
                "MPS_DENSE "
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
                        same_solver=loss("serial", "parallel") if cap >= 256 else [],
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()
    forward.apply_rank_boundary_gate = original_gate
    forward._prefetch_context = prefetch
