"""Development timings with a dense validation-only small-circuit reference."""

import json
import random
import statistics
import time

import torch
import torch.distributed as dist

from flagquantum.circuit import Circuit
from flagquantum.runtime.executors.mps.forward import (
    FactorizationWorkspacePolicy,
    execute_torch_distributed_mps_forward,
    gather_mps_for_validation,
)
from flagquantum.simulation.mps.factorization import (
    mps_gram_eigh_stats,
    reset_mps_gram_eigh_stats,
)


@torch.no_grad()
def compare(device):
    world = dist.get_world_size()
    gpu = device.type == "cuda"
    for n, depth, cap, strong in [
        (18, 9, 128, False),
        (20, 10, 256, False),
        (20, 10, 512, False),
        (18, 12, 128, True),
        (20, 13, 256, True),
        (20, 13, 512, True),
    ]:
        circuit = Circuit(n, device=device, dtype=torch.complex64)
        rng = random.Random(407)
        for layer in range(depth):
            for q in range(n):
                circuit.rx(q, torch.tensor(rng.uniform(-1.5, 1.5), device=device))
                if strong:
                    circuit.ry(q, torch.tensor(rng.uniform(-3, 3), device=device))
            for q in range(n - 1):
                angle = rng.uniform(1.1, 2.0) if strong else rng.uniform(-1.5, 1.5)
                circuit.rzz(q, q + 1, torch.tensor(angle, device=device))
        ir = circuit.to_ir()
        modes = ["gesvd", "automatic"]
        timings = {m: [] for m in modes}
        stats = {}
        for i in range(10):
            for m in modes if i % 2 == 0 else modes[::-1]:
                reset_mps_gram_eigh_stats()
                if gpu:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                dist.barrier()
                t = time.perf_counter()
                r = execute_torch_distributed_mps_forward(
                    ir,
                    device=device,
                    dtype=torch.complex64,
                    max_bond=cap,
                    canonical_truncation=True,
                    factorization_workspace_policy=(
                        None
                        if m == "automatic"
                        else FactorizationWorkspacePolicy(svd_driver=m)
                    ),
                )
                if gpu:
                    torch.cuda.synchronize(device)
                elapsed = 1e3 * (time.perf_counter() - t)
                peak = torch.cuda.max_memory_allocated(device) if gpu else 0
                ms = torch.tensor(elapsed, dtype=torch.float64, device=device)
                dist.all_reduce(ms, op=dist.ReduceOp.MAX)
                if i >= 2:
                    timings[m].append(ms.item())
                if i == 9:
                    summary = r.summary()
                    payload = torch.tensor(
                        [
                            peak,
                            mps_gram_eigh_stats()["selected_fp64"],
                            mps_gram_eigh_stats()["fallbacks"],
                            summary["communication_messages"],
                            summary["communication_bytes"],
                        ],
                        device=device,
                    )
                    traffic = [torch.zeros_like(payload) for _ in range(world)]
                    dist.all_gather(traffic, payload)
                    state = gather_mps_for_validation(r)
                    if dist.get_rank() == 0:
                        v = state.to_statevector().flatten().cpu().to(torch.complex128)
                        norm = v.norm().item()
                        v /= norm
                        if m == "automatic":
                            dense = v
                        fidelity = torch.vdot(v, dense).abs().square().item()
                        splits = [
                            rec
                            for rec in r.truncation_records
                            if rec["method"] == "svd"
                        ]
                        stats[m] = dict(
                            cap=cap,
                            strong=strong,
                            norm=norm,
                            svds=len(splits),
                            weight=sum(rec["discarded_weight"] for rec in splits),
                            min_gap=min(
                                (rec.get("singular_value_gap", 0.0) for rec in splits),
                                default=0.0,
                            ),
                            median_ms=statistics.median(timings[m]),
                            samples_ms=timings[m],
                            infidelity=1 - fidelity,
                            rank_ownership=r.shard_state.ownership,
                            rank_tensor_bytes=r.rank_tensor_bytes,
                            peak_selected_fallback_messages_bytes=[
                                a.tolist() for a in traffic
                            ],
                            rebalances=r.rebalance_count,
                        )
                        del v
                    del state
                del r
        if dist.get_rank() == 0:
            print(
                "MPS_WIDE_DEFAULT "
                + json.dumps(
                    dict(
                        device=torch.cuda.get_device_name(device) if gpu else "cpu",
                        torch=str(torch.__version__),
                        depth=depth,
                        n=n,
                        world_size=world,
                        local_world_size=world,
                        node_count=1,
                        distribution_semantics=summary["distribution_semantics"],
                        scalability_claim_allowed=False,
                        blockers=["single-host development measurement"],
                        stats=stats,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        dist.barrier()


if __name__ == "__main__":
    dist.init_process_group("gloo")
    try:
        compare(torch.device("cpu"))
    finally:
        dist.destroy_process_group()
