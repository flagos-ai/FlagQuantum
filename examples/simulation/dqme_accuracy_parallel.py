"""Compare packed and distributed adaptive trajectories with a dense CPU solve.

Run locally or with torchrun --standalone --nproc-per-node=2.
Use --cuda for a GPU per process and --checkpoint for sharded replay.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from typing import Any

import torch
import torch.distributed as dist

import flagquantum as fq


def solve(
    device: torch.device,
    *,
    packed: bool = False,
    distributed: bool = False,
    checkpoint: bool = False,
    budget: int | None = None,
) -> tuple[Any, torch.Tensor]:
    d = fq.dynamics
    energy = torch.tensor(0.1, dtype=torch.float64, device=device, requires_grad=True)
    system = d.OpenQuantumSystem(
        hamiltonian=fq.X(0) + 0.3 * fq.Z(0),
        coupling=fq.Z(0),
        bath=d.DrudeLorentzBath(
            reorganization_energy=energy, cutoff=1.0, temperature=0.5
        ),
    )
    solver = d.DQME(
        tolerance=1e-6,
        integrator="runge-kutta",
        compression="hermitian" if packed else None,
        shard_hierarchy=checkpoint,
        gradient_checkpointing=checkpoint,
    )
    result = fq.run(
        system,
        solver=solver,
        initial_state="0",
        times=[0.0, 0.05, 0.1, 0.15, 0.2],
        outputs=fq.expectation(fq.Z(0)),
        options=fq.ExecutionOptions(
            device=str(device),
            method="auto" if distributed else "density_matrix",
            require_gradients=True,
            memory_limit_bytes=budget,
        ),
    )
    assert result.convergence.converged
    if checkpoint or not distributed:
        assert bool(result.plan.shard) == checkpoint
    (grad,) = torch.autograd.grad(result.expectation()[-1], energy)
    return result, grad.cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument(
        "--budget", type=int, help="Storage limit in bytes for automatic placement"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    multi = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if args.checkpoint and not multi:
        parser.error("--checkpoint requires torchrun with multiple processes")
    if args.budget is not None and (not multi or args.checkpoint):
        parser.error("--budget requires automatic multi-process placement")
    device = "cuda" if args.cuda else "cpu"
    ref, expected = solve(torch.device("cpu"))
    with (
        fq.distributed(device=device, backend="nccl" if args.cuda else "gloo")
        if multi
        else nullcontext()
    ) as ctx:
        result, actual = solve(
            ctx.device if multi else torch.device(device),
            packed=not multi,
            distributed=multi,
            checkpoint=args.checkpoint,
            budget=args.budget,
        )
        report = result.convergence
        assert report.selected_tier == ref.convergence.selected_tier
        assert report.accuracy.bath_order == ref.convergence.accuracy.bath_order
        delta = float(
            (result.density_matrices.detach().cpu() - ref.density_matrices.detach())
            .abs()
            .max()
        )
        diff = float((actual - expected).abs())
        rk = result.rk4
        if multi:
            counts = torch.tensor(
                [(s.accepted, s.rejected) for s in rk.intervals], device=ctx.device
            )
            all_counts = [torch.empty_like(counts) for _ in range(ctx.world_size)]
            dist.all_gather(all_counts, counts, group=ctx.process_group)
            assert all(torch.equal(c, counts) for c in all_counts)
        assert delta < 1e-10 and diff < 1e-9
        if not multi or ctx.rank == 0:
            print(
                json.dumps(
                    dict(
                        device=device,
                        ranks=ctx.world_size if multi else 1,
                        checkpoint=args.checkpoint,
                        order=report.accuracy.bath_order,
                        trials=[
                            (
                                bath.order,
                                t.tier,
                                t.blocks,
                                t.sharded,
                                t.selection_reason,
                            )
                            for bath in report.accuracy.bath_history
                            for t in bath.tiers
                        ],
                        tier=report.selected_tier,
                        accepted=rk.accepted,
                        rejected=rk.rejected,
                        state_bytes=result.plan.state_bytes,
                        dense_bytes=ref.plan.state_bytes,
                        density_error=delta,
                        gradient_error=diff,
                        selection=result.plan.to_dict().get(
                            "selection_reason", "explicit"
                        ),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
