"""Time a sharded first-order solve and validate its gradient on the same grid.

Run torchrun --standalone --nproc-per-node=8 -m examples.simulation.dqme_training_scaling
--cuda --tiers 10 12 --steps 32. Defaults are small enough for two Gloo workers.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any

import torch
import torch.distributed as dist

import flagquantum as fq

d = fq.dynamics


def solve(
    parameters: torch.Tensor, tier: int, steps: int, checkpoint: bool
) -> tuple[torch.Tensor, Any]:
    bias, eta, decay = parameters.unbind()
    x = parameters.new_tensor([[0, 1], [1, 0]])
    z = parameters.new_tensor([[1, 0], [0, -1]])
    model = d.OpenQuantumSystem(
        hamiltonian=x + bias * z,
        coupling=z,
        bath=d.BosonicBath(
            (eta - 0.02j).repeat(10) / 10,
            decay
            + torch.arange(10, device=parameters.device, dtype=parameters.dtype) / 6,
        ),
    )
    result = fq.run(
        model,
        solver=d.DQME(
            max_tier=tier, shard_hierarchy=True, gradient_checkpointing=checkpoint
        ),
        initial_state="0",
        times=[0.005 * i for i in range(steps + 1)],
        options=fq.ExecutionOptions(
            device=str(parameters.device), require_gradients=parameters.requires_grad
        ),
    )
    rho = result.density_matrices
    loss = rho[-1, 0, 0].real + rho[:, 0, 1].real.mean()
    return loss, result.plan


def benchmark(ctx: Any, tier: int, args: argparse.Namespace) -> dict[str, Any]:
    dev = ctx.device
    base = torch.tensor([0.3, 0.16, 0.5], dtype=torch.float64, device=dev)

    def sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def trial() -> tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor]:
        p = base.clone().requires_grad_()
        dist.barrier(
            group=ctx.process_group, device_ids=[dev.index] if args.cuda else None
        )
        sync()
        if args.cuda:
            torch.cuda.reset_peak_memory_stats(dev)
        start = time.perf_counter()
        loss, plan = solve(p, tier, args.steps, args.checkpoint)
        sync()
        split = time.perf_counter()
        (grad,) = torch.autograd.grad(loss, p)
        sync()
        stop = time.perf_counter()
        peak = torch.cuda.max_memory_allocated(dev) if args.cuda else 0
        sample = base.new_tensor([stop - start, split - start, stop - split, peak])
        dist.all_reduce(sample, op=dist.ReduceOp.MAX, group=ctx.process_group)
        return loss.detach(), grad, plan, sample.cpu()

    _, gradient, plan, _ = trial()
    samples = []
    for _ in range(args.repeat):
        loss, actual, _, measure = trial()
        torch.testing.assert_close(actual, gradient, atol=1e-11, rtol=0)
        samples.append(measure.tolist())
    eps = 1e-5
    with torch.no_grad():
        numerical = torch.stack(
            [
                (
                    solve(base + delta, tier, args.steps, False)[0]
                    - solve(base - delta, tier, args.steps, False)[0]
                )
                / (2 * eps)
                for delta in torch.eye(3, dtype=base.dtype, device=dev) * eps
            ]
        )
    torch.testing.assert_close(gradient, numerical, atol=1e-9, rtol=0)
    info = plan.to_dict()
    comm = info["communication"]
    payload = torch.tensor(
        [
            comm["send_bytes"],
            comm["backward_send_bytes"],
            comm["recompute_send_bytes"],
        ],
        dtype=torch.int64,
        device=dev,
    )
    dist.all_reduce(payload, group=ctx.process_group)
    # Isolate one forward and one reverse halo exchange using actual splits.
    # This is not the exposed communication time of the overlapped solver.
    part = plan.shard.part
    send = base.new_zeros(sum(part.outgoing), 2, 2, 2)
    recv = base.new_empty(sum(part.incoming), 2, 2, 2)
    outgoing, incoming = list(part.outgoing), list(part.incoming)

    def round_trip() -> None:
        dist.all_to_all_single(recv, send, incoming, outgoing, group=ctx.process_group)
        dist.all_to_all_single(send, recv, outgoing, incoming, group=ctx.process_group)

    round_trip()
    sync()
    start = time.perf_counter()
    for _ in range(32):
        round_trip()
    sync()
    elapsed = base.new_tensor((time.perf_counter() - start) / 32)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=ctx.process_group)
    return dict(
        tier=tier,
        steps=args.steps,
        world=ctx.world_size,
        blocks=info["auxiliary_count"],
        kernel=info["coupling_kernel"],
        checkpoint=args.checkpoint,
        distribution_semantics=info["distribution_semantics"],
        scalability_claim_allowed=False,
        loss=loss.item(),
        gradient=gradient.tolist(),
        numerical=numerical.tolist(),
        max_error=(gradient - numerical).abs().max().item(),
        seconds=statistics.median(s[0] for s in samples),
        forward_s=statistics.median(s[1] for s in samples),
        backward_s=statistics.median(s[2] for s in samples),
        peak_MiB=max(s[3] for s in samples) / 2**20 if args.cuda else None,
        halo_bytes=dict(
            zip(("forward", "backward", "recompute"), payload.tolist(), strict=True)
        ),
        halo_round_trip_s=elapsed.item(),
        exchanges=comm["exchanges"],
        torch_version=torch.__version__,
        device=torch.cuda.get_device_name(dev) if args.cuda else "cpu",
        samples=samples,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--tiers", type=int, nargs="+", default=[2])
    args = parser.parse_args()
    if min(args.steps, args.repeat, *args.tiers) < 1:
        parser.error("positive tiers, steps and repeat required")
    with fq.distributed(
        device="cuda" if args.cuda else "cpu", backend="nccl" if args.cuda else "gloo"
    ) as ctx:
        for tier in args.tiers:
            result = benchmark(ctx, tier, args)
            if not ctx.rank:
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
