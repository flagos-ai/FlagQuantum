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
    from flagquantum.runtime.executors.mps import distribution as dx

    assist = dx._assist_sector
    original = fw._center_projection_policy

    def previous(*args):
        return False, False

    modes = ("one", "old", "half", "new")
    for n, depth, cap, order in [
        (17, 16, 128, "ascending"),
        (19, 16, 256, "ascending"),
        (21, 16, 512, "ascending"),
        (23, 15, 1024, "ascending"),
    ]:
        if not gpu and n > 21:
            continue
        parity = True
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
        samples = {m: [] for m in modes}
        states = {}
        stats = {}
        for i in range(6):
            for m in (modes if i % 2 == 0 else modes[::-1]):
                dx._assist_sector = (lambda cap: False) if m == "half" else assist
                w = 1 if m == "one" else world
                fw._center_projection_policy = previous if m == "old" else original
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
                            r.parity_boundary_splits,
                            sum(x["method"] == "svd" for x in r.truncation_records),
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
                        equal=all(torch.equal(x, y) for x, y in zip(states["old"], b)),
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
    dx._assist_sector = assist
    fw._center_projection_policy = original
    if not rank:
        dist.destroy_process_group(single)


if __name__ == "__main__":
    dist.init_process_group("gloo")
    torch.set_num_threads(1)
    compare(torch.device("cpu"))
    dist.destroy_process_group()
