"""Compare a singleton subgroup and the full sharded process group."""

import json
import random
import statistics
import time

import torch
import torch.distributed as dist

from flagquantum.circuit import Circuit
from flagquantum.runtime.executors.mps import forward as fw
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward as execute,
)
from flagquantum.runtime.executors.mps.forward import gather_mps_for_validation


from flagquantum.runtime.executors.mps.distribution import _contract_pair_matrix
from flagquantum.simulation.mps.factorization import _checked_gram_statistics

boundary = fw.apply_rank_boundary_gate
mode = "old"
count = 0


def send(x, dst):
    dist.send(torch.view_as_real(x.contiguous()), dst)


def recv(x, src):
    dist.recv(torch.view_as_real(x), src)
    return x


def distributed_gate(
    state, instruction, matrix, *, transport, identity, weights_left, right_work
):
    global count
    k = transport.cap
    if min(transport.left_before[1], transport.before[3]) != k:
        return boundary(
            state,
            instruction,
            matrix,
            transport=transport,
            identity=identity,
            weights_left=weights_left,
            right_work=right_work,
        )
    assert not weights_left and not identity
    count += 1
    i, j = sorted(instruction.wires)
    local = state.local_tensors
    split = mode == "new"
    extra = (2 * k * k * 8 + 4 * k * k * 16) + (
        2 * k * k * 16 - k * k * 8 if split else 0
    )
    info = None
    if state.rank == 0:
        b = transport.receive(src=1, reference=local[i])
        pair = _contract_pair_matrix(
            local[i], b, matrix, reverse=instruction.wires[0] > instruction.wires[1]
        )
        assert pair.shape == (1, 2 * k, 2 * k)
        packet = pair[..., k:].contiguous()
        handle = dist.isend(torch.view_as_real(packet), 1)
        x = pair[..., :k].to(torch.complex128)
        g = x @ x.mH
        handle.wait()
        g += recv(torch.empty_like(g), 1)
        values, vectors = torch.linalg.eigh(g)
        u = vectors[..., k:].flip(-1)
        s = values.flip(-1).clamp_min_(0).sqrt_().float()
        if split:
            basis = u.contiguous()
            handle = dist.isend(torch.view_as_real(basis), 1)
            v = (u.mH @ x).to(pair.dtype)
            handle.wait()
        else:
            v = (u.mH @ pair.to(u.dtype)).to(pair.dtype)
        u = u.to(pair.dtype)
        stats = []
        assert _checked_gram_statistics((u, s, v), k, stats)
        _, gap, weight = stats[0]
        local[i] = u.reshape(1, k, 2, k)
        if split:
            send(v, 1)
        else:
            transport.send(v.reshape(1, k, 2, k), dst=1)
        info = dict(
            bond=i,
            source="rank_boundary_gate",
            method="svd",
            rank=k,
            original_rank=2 * k,
            gradient_method="none",
            discarded_weight=weight,
            singular_value_gap=gap,
            svd_driver="gram_eigh_fp64",
        )
    else:
        b = local[j]
        transport.send(b, dst=0)
        x = recv(b.new_empty((1, 2 * k, k)), 0).to(torch.complex128)
        send(x @ x.mH, 0)
        if split:
            u = recv(torch.empty_like(x), 0)
            v = (u.mH @ x).to(b.dtype)
            assert torch.isfinite(v).all()
        if right_work is not None:
            right_work()
        if split:
            a = recv(torch.empty_like(v), 0)
            local[j] = torch.cat((a, v), -1).reshape(1, k, 2, k)
        else:
            local[j] = transport.receive(src=0, reference=b)
    return 4 + int(split), b.nbytes + 2 * k * k * 8 + extra, info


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
    global mode, count
    modes = ("one", "old", "half", "new")
    for n, depth, cap, order in [
        (19, 16, 256, "ascending"),
        (21, 16, 512, "ascending"),
        (23, 14, 1024, "ascending"),
    ]:
        if not gpu and cap > 256:
            continue
        circuit = Circuit(n, device=device, dtype=torch.complex64)
        rng = random.Random(407)
        for layer in range(depth):
            for q in range(n):
                circuit.rx(q, torch.tensor(rng.uniform(-1.5, 1.5), device=device))
                circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
            cuts = range(n - 1)
            if order == "descending" or (order == "alternate" and layer % 2):
                cuts = reversed(cuts)
            for q in cuts:
                circuit.rzz(
                    q + 1, q, torch.tensor(rng.uniform(1.1, 2.0), device=device)
                )
        ir = circuit.to_ir()
        samples = {m: [] for m in modes}
        states = {}
        stats = {}
        for i in range(6):
            for m in (modes if i % 2 == 0 else modes[::-1]):
                w = 1 if m == "one" else world
                count = 0
                mode = m
                fw.apply_rank_boundary_gate = (
                    distributed_gate if m in ("new", "half") else boundary
                )
                dist.barrier()
                if rank >= w:
                    continue
                group = single if w == 1 else None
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
                if 1 <= i <= 4:
                    samples[m].append(latency.item())
                if i == 5:
                    s = r.summary()
                    assert count or m in ("one", "old")
                    row = torch.tensor(
                        [
                            r.alignment_steps,
                            r.alignment_messages,
                            r.canonicalization.residual,
                            sum(
                                float(x["discarded_weight"])
                                for x in r.truncation_records
                            ),
                            len(r.shard_state.ownership[0]),
                            sum(x["method"] == "svd" for x in r.truncation_records),
                            peak,
                            s["communication_messages"],
                            s["communication_bytes"],
                            count,
                        ],
                        device=device,
                        dtype=torch.float64,
                    )
                    traffic = [torch.empty_like(row) for _ in range(w)]
                    dist.all_gather(traffic, row, group=group)
                    state = gather_mps_for_validation(r)
                    if not rank:
                        states[m] = [
                            a[0].cpu().to(torch.complex128) for a in state.tensors
                        ]
                        stats[m] = [x.tolist() for x in traffic]
                        if m == "new":
                            records = r.truncation_records
                        if m == "old":
                            same = records == r.truncation_records
                    del state
                del r
        if not rank:
            b = states["new"]

            def err(a, b=b):
                return 1 - abs(inner(a, b)) ** 2 / max(
                    1e-250, inner(a, a).real * inner(b, b).real
                )

            print(
                "MPS_BRICK "
                + json.dumps(
                    dict(
                        n=n,
                        cap=cap,
                        depth=depth,
                        order=order,
                        ms={m: statistics.median(v) for m, v in samples.items()},
                        stats=stats,
                        equal=all(
                            torch.equal(x, y)
                            for x, y in zip(states["old"], b, strict=True)
                        ),
                        records=same,
                        norm2=inner(b, b).real,
                        one_error=err(states["one"]),
                        half_error=err(states["half"]),
                        old_error=err(states["old"]),
                    )
                ),
                flush=True,
            )
        dist.barrier()
    fw.apply_rank_boundary_gate = boundary
    if not rank:
        dist.destroy_process_group(single)


if __name__ == "__main__":
    dist.init_process_group("gloo")
    torch.set_num_threads(1)
    compare(torch.device("cpu"))
    dist.destroy_process_group()
