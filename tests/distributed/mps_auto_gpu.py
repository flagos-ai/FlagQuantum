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


from flagquantum.simulation.mps.rank_local import apply_rank_local_mps_instruction


def previous_tail(state, instructions, index, dimensions, rotations, completed):
    if min(instructions[index].wires) in state.local_tensors:
        return
    start = max(instructions[index].wires)
    local = state.local_tensors
    cap = state.config.max_bond
    pending = None
    for pos in range(index + 1, len(instructions)):
        gate = instructions[pos]
        left = start + pos - index - 1
        if left + 1 not in local or gate.wires not in (
            (left, left + 1),
            (left + 1, left),
        ):
            break
        # In the saturated interior the next projection keeps the
        # existing bond size. Never consume its inputs ahead of time.
        if (
            pending is None
            and dimensions[left] == dimensions[left + 1] == dimensions[left + 2] == cap
        ):
            continue
        if (
            dimensions[left + 1] != 2 * dimensions[left + 2]
            or dimensions[left] <= dimensions[left + 2]
        ):
            break
        if pending is None:
            pending = gate.name
            continue
        if gate.name != pending:
            break
        ref = local[left]
        pair, info = apply_rank_local_mps_instruction(
            gate,
            (ref, local[left + 1]),
            state.config,
            bsz=1,
            dtype=ref.dtype,
            device=ref.device,
            matrix=rotations.pop(pos, None),
            identity=True,
        )
        assert info is not None
        local[left], local[left + 1] = pair
        completed[pos] = info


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
    if world != 2:
        return
    original = forward._forward_svd_policy
    tail = forward._advance_sweep_tail
    advanced = [0]

    def measured(*args):
        count = len(args[-1])
        tail(*args)
        advanced[0] += len(args[-1]) - count

    def baseline(device, **kw):
        kw["sweep_layout"] = None
        return original(device, **kw)

    for n, depth, cap, direction in [
        (15, 12, 96, "descending"),
        (19, 13, 320, "descending"),
        (21, 13, 640, "ascending"),
        (22, 13, 768, "alternate"),
        (23, 13, 1024, "descending"),
        (32, 10, 128, "descending"),
    ]:
        circuit = Circuit(n, device=device, dtype=torch.complex64)
        rng = random.Random(407)
        for layer in range(depth):
            for q in range(n):
                circuit.rx(q, torch.tensor(rng.uniform(-1.5, 1.5), device=device))
                circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
            cuts = range(n - 1)
            if direction == "descending" or (direction == "alternate" and layer % 2):
                cuts = reversed(cuts)
            for q in cuts:
                circuit.rzz(
                    q + 1, q, torch.tensor(rng.uniform(1.1, 2.0), device=device)
                )
        ir = circuit.to_ir()
        modes = ("direct", "ordered", "parallel")
        samples = {m: [] for m in modes}
        states = {}
        stats = {}
        w = world
        group = None
        for i in range(6 if gpu else 2):
            for m in (modes if i % 2 == 0 else modes[::-1]):
                dist.barrier()
                forward._forward_svd_policy = baseline if m == "direct" else original
                advanced[0] = 0
                forward._advance_sweep_tail = (
                    measured if m == "parallel" else previous_tail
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
                            advanced[0],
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
                            projected_cuts=sorted(
                                {
                                    rec["bond"]
                                    for rec in r.truncation_records
                                    if rec.get("original_rank", 0) > cap
                                }
                            ),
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
                "MPS_SECTOR "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "cpu",
                        torch=str(torch.__version__),
                        n=n,
                        depth=depth,
                        cap=cap,
                        direction=direction,
                        stats=stats,
                        infidelity={m: loss("direct", m) for m in modes[1:]},
                        same_solver=loss("ordered", "parallel"),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()
    forward._forward_svd_policy = original
    forward._advance_sweep_tail = tail
