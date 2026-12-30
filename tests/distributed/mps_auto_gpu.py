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
from flagquantum.simulation.mps.factorization import (
    mps_gram_eigh_stats,
    reset_mps_gram_eigh_stats,
)


from flagquantum.runtime.executors.mps.canonicalization import _TruncationSweep
from flagquantum.runtime.executors.mps.transport import (
    reset_mps_p2p_stats,
    mps_p2p_stats,
)
from flagquantum.simulation.mps import rank_local
from flagquantum.runtime.executors.mps import canonicalization as sweep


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
    chunk = sweep._alignment_chunk
    width = sweep.alignment_width
    factor = sweep.try_alignment_segment
    prepare = _TruncationSweep.prepare
    split = rank_local._split_pair_matrix
    modes = ("one", "old", "new")
    for n, depth, cap, order in [
        (64, 9, 32, "ascending"),
        (64, 10, 96, "descending"),
        (48, 11, 160, "ascending"),
        (48, 11, 192, "descending"),
        (40, 11, 256, "ascending"),
        (54, 10, 128, "ascending"),
        (128, 8, 64, "ascending"),
    ]:
        circuit = Circuit(n, device=device, dtype=torch.complex64)
        rng = random.Random(407)
        for layer in range(depth):
            for q in range(n):
                circuit.rx(q, torch.tensor(rng.uniform(-1.5, 1.5), device=device))
                circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
            for q in (
                reversed(range(n - 1))
                if order == "descending" or (order == "alternate" and layer % 2)
                else range(n - 1)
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
                phase = [0.0, 0.0]

                def route(self, *args, **kw):

                    if i != 5:
                        return prepare(self, *args, **kw)
                    started = time.perf_counter()
                    result = prepare(self, *args, **kw)
                    phase[0] += 1000 * (time.perf_counter() - started)
                    return result

                def profile(matrix, **kw):
                    started = time.perf_counter()
                    result = split(matrix, **kw)
                    if min(matrix.shape[-2:]) > cap:
                        phase[1] += 1000 * (time.perf_counter() - started)
                    return result

                totals = [0, 0]

                def checked(sites, **kw):
                    result = factor(sites, **kw)
                    totals[0] += len(sites)
                    if result is not None:
                        totals[1] += len(sites)
                    return result

                sweep._alignment_chunk = min if m == "old" else chunk
                sweep.alignment_width = (
                    (lambda site, cap: 0)
                    if m == "old" and cap not in (64, 128)
                    else width if gpu else (lambda site, cap: cap)
                )
                sweep.try_alignment_segment = checked if i == 5 else factor
                _TruncationSweep.prepare = route if i == 5 else prepare
                rank_local._split_pair_matrix = profile if i == 5 else split
                reset_mps_p2p_stats()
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
                if 1 <= i <= 4:
                    samples[m].append(latency.item())
                if i == 5:
                    s = r.summary()
                    counts = mps_gram_eigh_stats()
                    row = torch.tensor(
                        [
                            *phase,
                            mps_p2p_stats()["host_wait_seconds"] * 1000,
                            r.alignment_messages,
                            peak,
                            s["communication_messages"],
                            s["communication_bytes"],
                            counts["selected_fp64"],
                            counts["fallbacks"],
                            *totals,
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
                            prepare_split_wait_ms_alignmsgs_peak_msgs_bytes_selected_fallback=[
                                a.tolist() for a in traffic
                            ],
                            median_ms=statistics.median(samples[m]),
                            samples_ms=samples[m],
                            alignment_steps=r.alignment_steps,
                            discarded=sum(
                                v["discarded_weight"] for v in r.truncation_records
                            ),
                            residual=r.canonicalization.residual,
                            scalability_claim_allowed=False,
                            blockers=["single-host development comparison"],
                        )
                    del state
                del r
        if not rank:
            a, b = states["one"], states["new"]
            c = states["old"]
            loss = 1 - abs(inner(a, b)) ** 2 / (inner(a, a).real * inner(b, b).real)
            print(
                "MPS_SEG "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "cpu",
                        torch=str(torch.__version__),
                        n=n,
                        order=order,
                        depth=depth,
                        cap=cap,
                        stats=stats,
                        infidelity=loss,
                        speedup=stats["one"]["median_ms"] / stats["new"]["median_ms"],
                        gain=stats["old"]["median_ms"] / stats["new"]["median_ms"],
                        old_loss=1
                        - abs(inner(c, b)) ** 2 / (inner(c, c).real * inner(b, b).real),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()
    sweep._alignment_chunk = chunk
    sweep.alignment_width = width
    sweep.try_alignment_segment = factor
    _TruncationSweep.prepare = prepare
    rank_local._split_pair_matrix = split
    if not rank:
        dist.destroy_process_group(single)


if __name__ == "__main__":
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        compare(torch.device("cpu"))
    finally:
        dist.destroy_process_group()
