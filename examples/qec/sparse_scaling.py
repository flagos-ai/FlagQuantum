"""Single-node strong-scaling diagnostic for the sparse memory stage."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.runtime.distributed import (
    destroy_torch_distributed,
    init_torch_distributed,
)
from flagquantum.runtime.unified import SparsePlan, prepare_sparse, run_sparse


def fingerprint(report: dict[str, Any]) -> dict[str, Any]:
    keys = ("sha256", "input_sha256", "prediction_sha256", "shots", "errors")
    return {
        basis: {key: report["bases"][basis][key] for key in keys}
        for basis in ("z", "x")
    }


def compare(base: dict[str, Any], row: dict[str, Any]) -> dict[str, float]:
    if base["world_size"] != 1 or row["world_size"] <= 1:
        raise ValueError("comparison requires one rank followed by multiple ranks")
    if base.get("reuse_circuits", False) != row.get("reuse_circuits", False):
        raise ValueError("different circuit preparation modes")
    if base.get("native_enabled", False) != row.get("native_enabled", False):
        raise ValueError("different decoder implementations")
    for key in (
        "plan",
        "schema",
        "device",
        "hardware",
        "torch",
        "cuda",
        "stim",
        "threads",
        "fingerprint",
        "repeats",
    ):
        if base[key] != row[key]:
            raise ValueError(f"incompatible baseline field {key}")
    for run in (base, row):
        times = run["seconds"]
        if len(times) != run["repeats"] or not all(
            math.isfinite(t) and t > 0 for t in times
        ):
            raise ValueError("invalid timing samples")
    ratio = statistics.median(base["seconds"]) / statistics.median(row["seconds"])
    return dict(speedup=ratio, efficiency=ratio / row["world_size"])


def measure(
    plan: SparsePlan, device: str, repeats: int, *, reuse_circuits: bool = False
) -> dict[str, Any] | None:
    import stim

    plan.validate()
    if plan.autotune and not reuse_circuits:
        raise ValueError("autotuning requires --reuse-circuits for steady-state timing")
    if device not in ("cpu", "cuda"):
        raise ValueError("choose cpu or cuda")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if (
        not 2 <= repeats <= 50
        or world > plan.blocks
        or world != int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    ):
        raise ValueError(
            "use 2 to 50 repeats and at least one block per local rank on one node"
        )
    cuda = device == "cuda"
    if cuda and (torch.cuda.device_count() < world or not torch.cuda.is_available()):
        raise RuntimeError("CUDA requires one visible GPU per rank")
    ctx = init_torch_distributed(device=device, timeout_seconds=180)
    try:
        target = ctx.device
        hardware = torch.cuda.get_device_name(target) if cuda else os.uname().machine
        if world > 1:
            names: list[Any] = [None] * world
            dist.all_gather_object(names, hardware)
            if len(set(names)) != 1:
                raise ValueError("use matching device models")
            if cuda:
                ids: list[Any] = [None] * world
                dist.all_gather_object(
                    ids, str(torch.cuda.get_device_properties(target).uuid)
                )
                if len(set(ids)) != world:
                    raise ValueError("each rank must own a distinct CUDA device")
        setup_start = time.perf_counter()
        execute = (
            prepare_sparse(plan)
            if reuse_circuits
            else lambda context: run_sparse(plan, context)
        )
        setup = time.perf_counter() - setup_start if reuse_circuits else 0.0
        if world > 1 and reuse_circuits:
            setup_times = [setup] * world
            dist.all_gather_object(setup_times, setup)
            setup = max(setup_times)
        started = time.perf_counter()
        initial = execute(ctx)
        reference = fingerprint(initial)
        warmup = time.perf_counter() - started
        seconds = []
        peaks = []
        stages = []
        adjustments = []
        schedules = []
        for _ in range(repeats):
            if world > 1:
                dist.barrier()
            if cuda:
                torch.cuda.synchronize(target)
                torch.cuda.reset_peak_memory_stats(target)
            start = time.perf_counter()
            report = execute(ctx)
            if cuda:
                torch.cuda.synchronize(target)
            elapsed = time.perf_counter() - start
            allocated = torch.cuda.max_memory_allocated(target) if cuda else None
            reserved = torch.cuda.max_memory_reserved(target) if cuda else None
            timing = dict(
                compile=0.0, sampling=0.0, decode=0.0, communication_and_wait=0.0
            )
            for data in report["bases"].values():
                placement = data["placements"][ctx.rank]
                timing["compile"] += data["compile_seconds"]
                timing["sampling"] += placement["sampling_seconds"]
                timing["decode"] += placement["decode_seconds"]
                timing["communication_and_wait"] += data[
                    "communication_and_wait_seconds"
                ]
            timing["other"] = elapsed - sum(timing.values())
            local = (elapsed, allocated, reserved, timing)
            stats = [local] * world
            if world > 1:
                dist.all_gather_object(stats, local)
            if fingerprint(report) != reference:
                raise ArithmeticError(
                    "circuit, records or predictions changed across repeats"
                )
            if plan.balance:
                schedules.append(
                    {
                        b: dict(
                            schedule=v["balance"],
                            shots=[p["shots"] for p in v["placements"]],
                        )
                        for b, v in report["bases"].items()
                    }
                )
            if plan.adaptive:
                adjustments.append(
                    {
                        basis: [
                            {
                                key: p[key]
                                for key in (
                                    "initial_batch_size",
                                    "batch_size",
                                    "minimum_batch_size",
                                    "pressure_reductions",
                                    "pressure_recoveries",
                                    "refresh_seconds",
                                    "tuning_seconds",
                                )
                            }
                            for p in data["placements"]
                        ]
                        for basis, data in report["bases"].items()
                    }
                )
            slowest = max(range(world), key=lambda i: stats[i][0])
            seconds.append(stats[slowest][0])
            stages.append(dict(rank=slowest, seconds=stats[slowest][3]))
            if cuda:
                peaks.append(
                    [
                        dict(rank=i, allocated_bytes=s[1], reserved_bytes=s[2])
                        for i, s in enumerate(stats)
                    ]
                )
        if ctx.rank:
            return None
        for basis in report["bases"].values():
            del basis["circuit"]
        del report["elapsed_seconds"]
        report["blockers"] = [
            "Single-node diagnostic without release audit or process-wide peak memory"
        ]
        report["placements_scope"] = "last measured repeat"
        return dict(
            **report,
            schema="sparse-scaling-v1",
            device=device,
            hardware=hardware,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            stim=stim.__version__,
            threads=torch.get_num_threads(),
            backend=ctx.backend,
            fingerprint=reference,
            warmup_placements={
                b: data["placements"] for b, data in initial["bases"].items()
            },
            rank_zero_warmup_seconds=warmup,
            repeats=repeats,
            preparation_seconds=setup,
            seconds=seconds,
            slowest_rank_stages=stages,
            adaptive_by_repeat=adjustments,
            balance_by_repeat=schedules,
            median_seconds=statistics.median(seconds),
            shots_per_second=2 * plan.shots / statistics.median(seconds),
            cuda_peaks_by_repeat=peaks if cuda else None,
        )
    finally:
        destroy_torch_distributed()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--distance", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--shots", type=int, default=512)
    parser.add_argument(
        "--batch-size",
        type=int,
        help="BP limit 1 to 256, automatic per rank when omitted",
    )
    parser.add_argument(
        "--autotune",
        action="store_true",
        default=False,
        help="Probe safe BP sizes before decoding",
    )
    parser.add_argument(
        "--tuning-cache", help="Directory for reusing autotune measurements across runs"
    )
    parser.add_argument(
        "--adaptive",
        action="store_true",
        default=False,
        help="Monitor live workspace and refresh stale autotune measurements",
    )
    parser.add_argument(
        "--balance",
        action="store_true",
        default=False,
        help="Reassign remaining sparse blocks using measured rank speeds",
    )
    parser.add_argument(
        "--balance-interval",
        type=lambda value: value if value == "auto" else int(value),
        metavar="N|auto",
        help="Repeat balancing every 8 to 64 blocks per rank or choose auto (requires --balance)",
    )
    parser.add_argument("--workspace-mib", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--reuse-circuits", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    baseline = args.pop("baseline")
    device = args.pop("device")
    repeats = args.pop("repeats")
    reuse = args.pop("reuse_circuits")
    row = measure(SparsePlan(**args), device, repeats, reuse_circuits=reuse)
    if row is not None:
        if baseline:
            if baseline.resolve() == output.resolve():
                raise ValueError("keep the baseline separate")
            row["comparison"] = compare(json.loads(baseline.read_text()), row)
        output.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
