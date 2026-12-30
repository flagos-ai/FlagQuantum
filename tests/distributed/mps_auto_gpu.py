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
from flagquantum.runtime.executors.mps import forward as fw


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
    from flagquantum.runtime.executors.mps import lookahead

    original = fw._projected_layer_work
    advance = lookahead._advance_disjoint_layer
    hits = [0, 0]

    def count(*args, **kwargs):
        before = len(args[3])
        advance(*args, **kwargs)
        if kwargs.get("projected"):
            hits[
                int(all(q in args[0].local_tensors for q in args[1][args[2]].wires))
            ] += (len(args[3]) - before)

    modes = ("one", "old", "new")
    for n, depth, cap, order in [
        (32, 16, 64, "ascending"),
        (64, 16, 64, "ascending"),
        (64, 16, 64, "descending"),
        (32, 18, 128, "ascending"),
        (32, 16, 64, "alternate"),
    ]:
        circuit = Circuit(n, device=device, dtype=torch.complex64)
        rng = random.Random(407)
        for layer in range(depth):
            for q in range(n):
                circuit.rx(q, torch.tensor(rng.uniform(-1.5, 1.5), device=device))
                circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
            for q in (
                reversed(range(layer % 2, n - 1, 2))
                if order == "descending" or (order == "alternate" and layer % 2)
                else range(layer % 2, n - 1, 2)
            ):
                circuit.rzz(
                    q, q + 1, torch.tensor(rng.uniform(1.1, 2.0), device=device)
                )
        ir = circuit.to_ir()
        samples = {m: [] for m in modes}
        states = {}
        stats = {}
        for i in range(6):
            for m in (modes if i % 2 == 0 else modes[::-1]):
                w = 1 if m == "one" else world
                hits[:] = [0, 0]
                lookahead._advance_disjoint_layer = count if i == 5 else advance
                fw._projected_layer_work = (
                    (lambda *a, **k: None) if m == "old" else original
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
                    row = torch.tensor(
                        [
                            r.alignment_steps,
                            r.alignment_messages,
                            r.canonicalization.residual,
                            sum(
                                float(x["discarded_weight"])
                                for x in r.truncation_records
                            ),
                            *hits,
                            peak,
                            s["communication_messages"],
                            s["communication_bytes"],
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

            def err(a):
                return 1 - abs(inner(a, b)) ** 2 / max(
                    1e-250, inner(a, a).real * inner(b, b).real
                )

            print(
                "MPS_BRICK "
                + json.dumps(
                    dict(
                        n=n,
                        cap=cap,
                        order=order,
                        ms={m: statistics.median(v) for m, v in samples.items()},
                        stats=stats,
                        equal=all(torch.equal(x, y) for x, y in zip(states["old"], b)),
                        records=same,
                        norm2=inner(b, b).real,
                        one_error=err(states["one"]),
                        old_error=err(states["old"]),
                    )
                ),
                flush=True,
            )
        dist.barrier()
    fw._projected_layer_work = original
    lookahead._advance_disjoint_layer = advance
    if not rank:
        dist.destroy_process_group(single)


if __name__ == "__main__":
    dist.init_process_group("gloo")
    torch.set_num_threads(1)
    compare(torch.device("cpu"))
    dist.destroy_process_group()
