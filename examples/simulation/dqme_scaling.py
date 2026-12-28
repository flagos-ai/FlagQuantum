"""Launch with torchrun --standalone --nproc-per-node=2 -m examples.simulation.dqme_scaling [--cuda]."""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from typing import TypeVar

import torch
import torch.distributed as dist

import flagquantum as fq

d = fq.dynamics
T = TypeVar("T")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument(
        "--graph", action="store_true", help="Capture the sharded interval with NCCL"
    )
    parser.add_argument("--tiers", type=int, nargs="+", default=[3, 5, 6])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.graph and not args.cuda:
        parser.error("--graph requires --cuda")
    if min(*args.tiers, args.steps, args.repeat) < 1:
        parser.error("positive tiers, steps and repeat required")
    torch.set_num_threads(1)
    device = "cuda" if args.cuda else "cpu"
    with fq.distributed(device=device, backend="nccl" if args.cuda else "gloo") as ctx:
        group = ctx.process_group
        dev = ctx.device

        def sync() -> None:
            if args.cuda:
                torch.cuda.synchronize(dev)

        def barrier() -> None:
            dist.barrier(group=group, device_ids=[dev.index] if args.cuda else None)
            sync()

        def measure(fn: Callable[[], T], parallel: bool) -> tuple[T, float, int | None]:
            fn()
            sync()
            times, peaks = [], []
            for _ in range(args.repeat):
                if parallel:
                    barrier()
                if args.cuda:
                    torch.cuda.reset_peak_memory_stats(dev)
                start = time.perf_counter()
                value = fn()
                sync()
                elapsed = time.perf_counter() - start
                if args.cuda:
                    peaks.append(torch.cuda.max_memory_allocated(dev))
                if parallel:
                    t = torch.tensor(elapsed, dtype=torch.float64, device=dev)
                    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
                    elapsed = t.item()
                times.append(elapsed)
                if len(times) < args.repeat:
                    del value
            return value, statistics.median(times), max(peaks, default=None)

        a = fq.Register(1, name="a")
        b = fq.Register(1, name="b")
        model = d.OpenQuantumSystem(
            registers=[a, b],
            hamiltonian=fq.X(a)
            + 0.3 * fq.Z(a)
            + 0.2 * fq.X(b)
            + 0.1 * fq.Z(a) * fq.Z(b),
            coupling=fq.Z(a),
            bath=d.BosonicBath(
                eta=[(0.16 - 0.02j) / 10] * 10, gamma=torch.linspace(0.5, 2.0, 10)
            ),
            collapse_ops=[0.1 * fq.Sm(b)],
        )
        if not ctx.rank:
            print(
                json.dumps(
                    dict(
                        torch=torch.__version__,
                        device=torch.cuda.get_device_name(dev) if args.cuda else "cpu",
                        world=ctx.world_size,
                        steps=args.steps,
                        repeats=args.repeat,
                    )
                ),
                flush=True,
            )
        for tier in args.tiers:

            def execute(shard: bool, tier: int = tier) -> fq.dynamics.DQMEResult:
                return fq.run(
                    model,
                    solver=d.DQME(
                        max_tier=tier,
                        store_hierarchy="none",
                        shard_hierarchy=shard,
                        cuda_graph=shard and args.graph,
                    ),
                    initial_state={a: 0, b: 0},
                    times=[i * 0.005 for i in range(args.steps + 1)],
                    options=fq.ExecutionOptions(device=str(dev)),
                )

            barrier()
            if not ctx.rank:
                ref, single, one_peak = measure(lambda: execute(False), False)
                target = ref.density_matrices.cpu()
                del ref
            barrier()
            result, multi, local_peak = measure(lambda: execute(True), True)
            info = result.plan.to_dict()
            part = result.plan.shard.part
            send = torch.zeros(
                sum(part.outgoing), 4, 4, 2, device=dev, dtype=torch.float64
            )
            recv = send.new_empty(sum(part.incoming), 4, 4, 2)

            def replay(send=send, recv=recv, part=part, info=info) -> None:
                for _ in range(info["communication"]["exchanges"]):
                    dist.all_to_all_single(
                        recv,
                        send,
                        list(part.incoming),
                        list(part.outgoing),
                        group=group,
                    )

            _, replay_time, _ = measure(replay, True)
            row = [
                *info["rank_ownership"],
                info["local_state_bytes"],
                local_peak or 0,
                info["communication"]["send_bytes"],
                info["halo_bytes"],
            ]
            local = torch.tensor(row, device=dev, dtype=torch.long)
            records = [torch.empty_like(local) for _ in range(ctx.world_size)]
            dist.all_gather(records, local, group=group)
            trajectory = result.density_matrices
            assert trajectory.dtype == torch.complex128 and trajectory.device == dev
            if not ctx.rank:
                error = (trajectory.cpu() - target).abs().max().item()
                torch.testing.assert_close(trajectory.cpu(), target, atol=1e-11, rtol=0)
                starts, stops, local_bytes, peaks, sent, halos = zip(
                    *(v.tolist() for v in records), strict=True
                )
                print(
                    json.dumps(
                        dict(
                            tier=tier,
                            world_size=info["world_size"],
                            local_world_size=info["local_world_size"],
                            node_count=info["node_count"],
                            rank_ownership=list(zip(starts, stops, strict=True)),
                            local_state_bytes=local_bytes,
                            distribution_semantics=info["distribution_semantics"],
                            scalability_claim_allowed=info["scalability_claim_allowed"],
                            blockers=info["blockers"],
                            backend=info["backend"],
                            cuda_graph=info["cuda_graph"],
                            halo_exchange=info["halo_exchange"],
                            blocks=info["auxiliary_count"],
                            single_s=single,
                            sharded_s=multi,
                            speedup=single / multi,
                            single_peak_bytes=one_peak,
                            rank_peak_bytes=peaks if args.cuda else None,
                            halo_bytes=halos,
                            send_bytes=sum(sent),
                            exchanges=info["communication"]["exchanges"],
                            warmup_exchanges=info["communication"]["warmup_exchanges"],
                            replay_s=replay_time,
                            max_error=error,
                        )
                    ),
                    flush=True,
                )
            del replay, result, trajectory, send, recv, local, records
            barrier()


if __name__ == "__main__":
    main()
