"""Development timings with a dense validation-only small-circuit reference."""

import json
import math
import random
import statistics
import time

import torch
import torch.distributed as dist

from flagquantum.circuit import Circuit
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward,
    gather_mps_for_validation,
)


@torch.no_grad()
def compare(device):
    world = dist.get_world_size()
    gpu = device.type == "cuda"
    for depth, original, aligned in [(6, 16, 8), (7, 32, 16), (8, 64, 16)]:
        n = 16
        circuit = Circuit(n, device=device, dtype=torch.complex128)
        rng = random.Random(302)
        dense = torch.zeros((2,) * n, dtype=torch.complex128)
        dense.flatten()[0] = 1
        zz = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float64)
        for _ in range(depth):
            for q in range(n):
                x = rng.uniform(-1.5, 1.5)
                circuit.rx(q, torch.tensor(x, dtype=torch.float64, device=device))
                dense = math.cos(x / 2) * dense - 1j * math.sin(x / 2) * dense.flip(
                    (q,)
                )
            for q in range(n - 1):
                x = rng.uniform(-1.5, 1.5)
                circuit.rzz(
                    q, q + 1, torch.tensor(x, dtype=torch.float64, device=device)
                )
                dense *= torch.exp(-0.5j * x * zz).reshape(
                    (1,) * q + (2, 2) + (1,) * (n - 2 - q)
                )
        ir = circuit.to_ir()
        modes = ["original", "canonical"]
        timings = {m: [] for m in modes}
        stats = {}
        for i in range(16):
            for m in modes if i % 2 == 0 else modes[::-1]:
                opt = m == "canonical"
                cap = aligned if opt else original
                if gpu:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                dist.barrier()
                t = time.perf_counter()
                r = execute_torch_distributed_mps_forward(
                    ir,
                    device=device,
                    dtype=torch.complex128,
                    max_bond=cap,
                    canonical_truncation=opt,
                )
                if gpu:
                    torch.cuda.synchronize(device)
                elapsed = 1e3 * (time.perf_counter() - t)
                peak = torch.cuda.max_memory_allocated(device) if gpu else 0
                ms = torch.tensor(elapsed, dtype=torch.float64, device=device)
                dist.all_reduce(ms, op=dist.ReduceOp.MAX)
                if i >= 4:
                    timings[m].append(ms.item())
                if i == 15:
                    summary = r.summary()
                    payload = torch.tensor(
                        [
                            peak,
                            summary["communication_messages"],
                            summary["communication_bytes"],
                        ],
                        device=device,
                    )
                    traffic = [torch.zeros_like(payload) for _ in range(world)]
                    dist.all_gather(traffic, payload)
                    state = gather_mps_for_validation(r)
                    if dist.get_rank() == 0:
                        v = state.to_statevector().flatten().cpu()
                        fidelity = (
                            torch.vdot(v, dense.flatten()).abs().square()
                            / torch.vdot(v, v).real
                        ).item()
                        stats[m] = dict(
                            cap=cap,
                            median_ms=statistics.median(timings[m]),
                            samples_ms=timings[m],
                            infidelity=1 - fidelity,
                            rank_ownership=r.shard_state.ownership,
                            rank_tensor_bytes=r.rank_tensor_bytes,
                            peak_messages_bytes=[a.tolist() for a in traffic],
                            rebalances=r.rebalance_count,
                        )
                        del v
                    del state
                del r
        if dist.get_rank() == 0:
            print(
                "MPS_AUTO_PAIR "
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
