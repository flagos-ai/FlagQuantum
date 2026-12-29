"""Run a distributed forward sweep with torchrun and the installed FlagQuantum."""

import json
import math
import os
import random
import statistics
import time
from importlib.metadata import version

import torch
import torch.distributed as dist

import flagquantum as fq
import flagquantum.runtime as fqr


def build_circuit(device: torch.device) -> fq.Circuit:
    """Build identical gates and angles on every rank."""
    rng = random.Random(618)
    circuit = fq.Circuit(26, device=device, dtype=torch.complex64)
    for q in range(26):
        circuit.ry(q, rng.uniform(-2, 2))
    for _ in range(20):
        qubits = list(range(26))
        rng.shuffle(qubits)
        for i in range(0, 26, 2):
            target, control = qubits[i : i + 2]
            circuit.gate("cry", (control, target), theta=rng.random())
            circuit.cz(control, target).rx(target, rng.random())
    return circuit


def main() -> None:
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        circuit = build_circuit(device)
        timings = []
        for iteration in range(13):
            dist.barrier()
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            result = fqr.run_native(
                circuit, mode="distributed_statevector", device=device
            )
            torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - start) * 1000)
            if iteration < 12:
                del result

        # Reduce small diagnostics while leaving the state distributed.
        elapsed = torch.tensor(timings, device=device, dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        amplitudes = result.shard_state.amplitudes
        probability = amplitudes.abs().square().sum(dtype=torch.float64)
        dist.all_reduce(probability)
        if not math.isclose(probability.item(), 1.0, abs_tol=3e-5):
            raise RuntimeError("Distributed state is not normalized")
        if dist.get_rank() == 0:
            print(
                json.dumps(
                    dict(
                        flagquantum=version("flagquantum"),
                        ranks=dist.get_world_size(),
                        norm_squared=probability.item(),
                        first_ms=elapsed[0].item(),
                        median_ms=statistics.median(elapsed[3:].tolist()),
                        rank_zero_state_bytes=amplitudes.nbytes,
                        rank_zero_exchange_bytes=result.communication_bytes,
                    ),
                    indent=2,
                )
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
