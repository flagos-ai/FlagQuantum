"""Measure automatic versus fixed DQME training on one device or under torchrun."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from contextlib import nullcontext
from typing import Any, Literal

import torch
import torch.distributed as dist

import flagquantum as fq


def benchmark(ctx: Any, device: torch.device, repeat: int) -> dict[str, Any]:
    d = fq.dynamics
    sharded = ctx is not None
    cuda = device.type == "cuda"
    x = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=device, dtype=torch.float64)
    z = torch.diag(x.new_tensor([1.0, -1.0]))

    def trial(tier: int | Literal["auto"]) -> tuple[Any, torch.Tensor, float, int]:
        bias = x.new_tensor(0.3, requires_grad=True)
        model = d.OpenQuantumSystem(
            hamiltonian=x + bias * z,
            coupling=z,
            bath=d.BosonicBath([0.16 - 0.08j, 0.04], [1.0, 2.0]),
        )
        if sharded:
            dist.barrier(
                group=ctx.process_group, device_ids=[device.index] if cuda else None
            )
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        result = fq.run(
            model,
            solver=d.DQME(max_tier=tier, shard_hierarchy=sharded),
            initial_state="0",
            times=[i / 10 for i in range(21)],
            outputs=fq.expectation(fq.Z(0)),
            options=fq.ExecutionOptions(device=str(device), require_gradients=True),
        )
        (grad,) = torch.autograd.grad(result.expectation()[-1], bias)
        if cuda:
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) if cuda else 0
        sample = x.new_tensor([seconds, peak])
        if sharded:
            dist.all_reduce(sample, op=dist.ReduceOp.MAX, group=ctx.process_group)
        return result, grad, float(sample[0]), int(sample[1])

    warm, _, _, _ = trial("auto")
    report = warm.convergence
    assert report.converged
    selected = report.selected_tier
    del warm
    fixed, ref_grad, _, _ = trial(selected)
    baseline = fixed.expectation().detach().clone()
    del fixed
    high, _, _, _ = trial(12)
    error = float((baseline - high.expectation().detach()).abs().max())
    assert error <= report.tolerance
    del high
    samples: dict[str, list[float]] = {"auto": [], "fixed": []}
    peaks = {"auto": 0, "fixed": 0}
    gradient_error = 0.0
    for i in range(repeat):
        for name in (("auto", "fixed") if i % 2 == 0 else ("fixed", "auto")):
            result, grad, seconds, peak = trial("auto" if name == "auto" else selected)
            torch.testing.assert_close(
                result.expectation().detach(), baseline, atol=1e-11, rtol=0
            )
            torch.testing.assert_close(grad, ref_grad, atol=1e-11, rtol=0)
            gradient_error = max(gradient_error, float((grad - ref_grad).abs()))
            samples[name].append(seconds)
            peaks[name] = max(peaks[name], peak)
            del result
    times = {k: statistics.median(v) for k, v in samples.items()}
    return dict(
        ranks=ctx.world_size if sharded else 1,
        device=str(device),
        tier=selected,
        seconds=times,
        ratio=times["auto"] / times["fixed"],
        peak_bytes=peaks if cuda else None,
        error_vs_12=error,
        gradient_error=gradient_error,
        gradient=float(ref_grad),
        final_z=float(baseline[-1]),
        repeat=repeat,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    torch.set_num_threads(1)
    device = "cuda" if args.cuda else "cpu"
    multi = int(os.environ.get("WORLD_SIZE", "1")) > 1
    with (
        fq.distributed(device=device, backend="nccl" if args.cuda else "gloo")
        if multi
        else nullcontext()
    ) as ctx:
        record = benchmark(
            ctx, ctx.device if multi else torch.device(device), args.repeat
        )
        if not multi or ctx.rank == 0:
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
