"""Measure the default distributed TN trainer on mixed rotation grids.

    torchrun --standalone --nproc-per-node=4 -m benchmarks.runners.tn.grid_training

For two hosts use four or eight workers per host and a common rendezvous.
Pass --deep for the 64- and 100-qubit single-slice replay cases on 16 GPUs.
Pass --scaling for the same sparse grids on eight and sixteen workers.
Pass --streamed for sixteen slices on four or eight workers. Use --reverse
on a second launch to check whether the topology order affects the result.
Run the same script on both revisions. Compare all six losses and final angles
in each JSON row across revisions before comparing timings. The in-run check
only tests agreement across workers and repeats. This is a development
benchmark, not a certification of capacity expansion.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from collections.abc import Iterator
from typing import Any

import torch
import torch.distributed as dist

from flagquantum import Circuit
from flagquantum.experimental.distributed import train_distributed_tensor_network

_CASES = (
    (144, 7, 81, 0.1),
    (144, 7, 33, 0.1),
    (144, 7, 7, 0.1),
    (169, 6, 29, 0.0),
    (225, 6, 29, 0.0),
    (289, 6, 29, 0.0),
)


_DEEP_CASES = (
    (64, 12, 103, 0.3),
    (100, 10, 7, 0.2),
    (64, 12, 59, 0.3),
    (64, 12, 21, 0.3),
)


_SCALING_CASES = ((100, 9, 398, 0.25), (64, 11, 397, 0.3))


_STREAMED_CASES = (
    (64, 12, 103, 0.3),
    (64, 12, 21, 0.3),
    (64, 12, 23, 0.3),
    (64, 12, 45, 0.3),
    (100, 10, 7, 0.2),
)


def _pairs(side: int, layer: int) -> Iterator[tuple[int, int]]:
    for line in range(side):
        for j in range((layer // 2) % 2, side - 1, 2):
            if layer % 2:
                yield j * side + line, (j + 1) * side + line
            else:
                yield line * side + j, line * side + j + 1


def _grid(
    device: torch.device, qubits: int, depth: int, seed: int, drop: float
) -> tuple[Circuit, list[torch.Tensor]]:
    rng = random.Random(seed)
    circuit = Circuit(qubits, device=device, dtype=torch.complex128)
    parameters = []
    for layer in range(depth):
        for wire in range(qubits):
            angle = torch.tensor(
                rng.uniform(-0.24, 0.24),
                device=device,
                dtype=torch.float64,
                requires_grad=True,
            )
            parameters.append(angle)
            rng.choice((circuit.rx, circuit.ry, circuit.rz))(wire, theta=angle)
        for control, target in _pairs(math.isqrt(qubits), layer):
            if layer in (0, depth - 1) or rng.random() >= drop:
                circuit.cx(control, target)
    return circuit, parameters


def _measure(
    device: torch.device, qubits: int, depth: int, seed: int, drop: float
) -> dict[str, Any]:
    observable = dict.fromkeys(range(qubits), "z")
    samples = []
    partitions = []
    steps = 6
    reference = torch.empty(qubits * depth + steps, device=device, dtype=torch.float64)
    for iteration in range(16):
        circuit, parameters = _grid(device, qubits, depth, seed, drop)
        dist.barrier()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        result = train_distributed_tensor_network(
            circuit, parameters, steps=steps, observable=observable
        )
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device)
        actual = torch.cat(
            (reference.new_tensor(result.losses), torch.stack(parameters).detach())
        )
        if iteration == 0:
            reference.copy_(actual)
            dist.broadcast(reference, 0)
        sample = reference.new_tensor(
            [
                elapsed,
                peak,
                (actual - reference).abs().max().nan_to_num(nan=math.inf).item(),
                result.nonfinite_parameter_gradient_count,
            ]
        )
        dist.all_reduce(sample, op=dist.ReduceOp.MAX)
        seconds, allocated, error, bad = sample.tolist()
        if not math.isfinite(error) or error >= 1e-12 or bad:
            raise RuntimeError("grid training diverged across workers or repeats")
        samples.append((seconds, int(allocated), error))
        partitions.append(
            result.step_records[-1]["reverse"].get("partition", "independent")
        )
        del circuit, parameters, actual
    summary = result.summary()
    return dict(
        qubits=qubits,
        depth=depth,
        seed=seed,
        drop=drop,
        world=dist.get_world_size(),
        nodes=result.node_count,
        gpu=torch.cuda.get_device_name(device),
        torch_version=torch.__version__,
        first_seconds=samples[0][0],
        warm_ms_per_step=1000 * statistics.median(s[0] for s in samples[1:]) / steps,
        peak_allocated_bytes=max(s[1] for s in samples),
        max_error=max(s[2] for s in samples),
        call_seconds=[s[0] for s in samples],
        partitions=partitions,
        task_identity=result.task_plan_identity,
        tasks_by_rank=summary["tasks_by_rank"],
        world_size=summary["world_size"],
        node_count=summary["node_count"],
        local_world_size=summary["local_world_size"],
        distribution_semantics=summary["distribution_semantics"],
        parameter_owner_ranks=summary["parameter_owner_ranks"],
        communication_bytes=summary["communication_bytes"],
        local_memory_bytes_by_rank=summary["local_memory_bytes_by_rank"],
        scalability_blockers=summary["scalability_blockers"],
        local_cuda_graph_replays=result.step_records[-1]["reverse"][
            "local_cuda_graph_replays"
        ],
        losses=reference[:steps].tolist(),
        angles=reference[steps:].tolist(),
        scalability_claim_allowed=False,
    )


def _cases(argv: list[str] | None = None) -> tuple[tuple[int, int, int, float], ...]:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for flag, suite, help_text in (
        ("--deep", _DEEP_CASES, "run the 10- and 12-layer grids"),
        ("--streamed", _STREAMED_CASES, "run multi-slice grids"),
        (
            "--scaling",
            _SCALING_CASES,
            "compare sparse grids on eight and sixteen workers",
        ),
    ):
        group.add_argument(
            flag, dest="suite", action="store_const", const=suite, help=help_text
        )
    parser.add_argument("--reverse", action="store_true", help="reverse the case order")
    args = parser.parse_args(argv)
    cases: tuple[tuple[int, int, int, float], ...] = args.suite or _CASES
    return cases[::-1] if args.reverse else cases


if __name__ == "__main__":
    cases = _cases()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        for case in cases:
            row = _measure(device, *case)
            if dist.get_rank() == 0:
                print(json.dumps(row, allow_nan=False), flush=True)
    finally:
        dist.destroy_process_group()
