"""Paired measurement for the capped planner, with no MPS tuning switches."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
import torch.distributed as dist

from benchmarks import mps_forward_strong_scaling as suite
from flagquantum.runtime.executors.mps import distribution, forward
from flagquantum.runtime.executors.mps.transport import (
    mps_p2p_stats,
    reset_mps_p2p_stats,
)
from flagquantum.simulation.mps import rank_local
from flagquantum.simulation.mps.factorization import (
    mps_gram_eigh_stats,
    reset_mps_gram_eigh_stats,
)

BASE = "fe97ba1d2f267973012b070667e3d1ebd7c041a2"
PATCH = "50d9bd26364f434704a8dd24a76360722864803b"
BASE_HASH = "b55f2cd9590b00988af967c0747f1a429227cc4b699522e94a2e07307b43e1c7"
PATCH_HASH = "07ced34d153c4253e6dc8b360c7c2259c3e331291ce3030be140a2f781634b8c"


def executors(control: Path) -> dict[str, Any]:
    """Load the verified parent module alongside the candidate in each rank."""
    for path, expected in (
        (control, BASE_HASH),
        (Path(rank_local.__file__), PATCH_HASH),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"source mismatch at {path}")
    spec = importlib.util.spec_from_file_location(
        rank_local.__package__ + "._control", control
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("missing control")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {"base": module, "patch": rank_local}


def measure(output: Path, device: torch.device) -> None:
    rank = dist.get_rank()
    world = dist.get_world_size()
    modules = executors(output.parent / "control_local.py")
    switches = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(("FQ_MPS_", "FQ_TRITON_MPS_"))
    }
    if switches:
        raise ValueError(f"unexpected overrides: {sorted(switches)}")
    manifest, digest = suite.load_manifest(suite.DEFAULT_MANIFEST)
    case = suite.primary_case(manifest)
    gates = suite.gates_for(case)
    ir = suite._make_circuit_ir(case, gates, device)
    gpu = device.type == "cuda"
    uuid = str(torch.cuda.get_device_properties(device).uuid) if gpu else f"cpu-{rank}"
    uuids: list[Any] = [None] * world
    dist.all_gather_object(uuids, uuid)
    if len(set(uuids)) != world:
        raise RuntimeError("duplicate devices")
    times: dict[str, list[float]] = {key: [] for key in modules}
    checks: dict[str, Any] = {}
    order = ["base", "patch", "patch", "base"] + [
        "base",
        "patch",
        "patch",
        "base",
        "patch",
        "base",
        "base",
        "patch",
    ] * 4
    with torch.no_grad():
        for step, key in enumerate(order):
            # Each worker runs one arm at a time. Bind both import sites
            # outside the timer so local and remote gates use the same version.
            forward._apply_rank_local_instruction = modules[
                key
            ].apply_rank_local_mps_instruction
            distribution._apply_two_mps_tensors_with_info = modules[
                key
            ].apply_two_mps_tensors_with_info
            reset_mps_p2p_stats()
            reset_mps_gram_eigh_stats()
            dist.barrier()
            if gpu:
                torch.cuda.synchronize(device)
            start = perf_counter()
            result = forward.execute_torch_distributed_mps_forward(
                ir, device=device, dtype=torch.complex64, max_bond=case.cap
            )
            if gpu:
                torch.cuda.synchronize(device)
            elapsed = torch.tensor(
                (perf_counter() - start) * 1000, device=device, dtype=torch.float64
            )
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            times[key].append(elapsed.item())
            if step >= len(order) - 2:
                counters: list[Any] = [None] * world
                dist.all_gather_object(counters, mps_gram_eigh_stats())
                communication: list[Any] = [None] * world
                dist.all_gather_object(communication, mps_p2p_stats())
                candidate, _ = suite._cpu_candidate(result, rank=rank)
                if rank == 0:
                    assert candidate is not None
                    state = hashlib.sha256()
                    for site in candidate:
                        state.update(site.contiguous().numpy().tobytes())
                    records = [
                        result.truncation_records,
                        result.partition_history,
                        result.bond_dimensions,
                        result.rank_tensor_bytes,
                    ]
                    checks[key] = dict(
                        counters=counters,
                        communication=communication,
                        driver=result.shard_state.config.svd_driver,
                        layout_sha256=hashlib.sha256(
                            json.dumps(records[1:]).encode()
                        ).hexdigest(),
                        discarded_weight=sum(
                            r["discarded_weight"] for r in result.truncation_records
                        ),
                        state_sha256=state.hexdigest(),
                        metadata_sha256=hashlib.sha256(
                            json.dumps(records, sort_keys=True).encode()
                        ).hexdigest(),
                        migrations=result.rebalance_count,
                        accuracy=suite._correctness_case(
                            case=case,
                            gates=gates,
                            candidate=candidate,
                            manifest=manifest,
                            cutoff=0.0,
                        ),
                    )
            del result
    if rank == 0:
        medians = {k: statistics.median(v[2:]) for k, v in times.items()}
        row = dict(
            base=BASE,
            patch=PATCH,
            source=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            world=world,
            uuids=uuids,
            torch=str(torch.__version__),
            backend=dist.get_backend(),
            manifest=digest,
            flags=switches,
            case=case.name,
            cap=case.cap,
            order=order,
            warmup_per_arm=2,
            samples_ms=times,
            median_ms=medians,
            checks=checks,
        )
        output.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        print(world, medians, flush=True)
        if not all(c["accuracy"]["passed"] for c in checks.values()):
            raise RuntimeError("state check failed")
        if checks["base"]["migrations"] != checks["patch"]["migrations"]:
            raise RuntimeError("migration count mismatch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = torch.device("cpu" if args.cpu else f"cuda:{os.environ['LOCAL_RANK']}")
    if not args.cpu:
        torch.cuda.set_device(device)
    dist.init_process_group("gloo" if args.cpu else "nccl")
    try:
        measure(args.output, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
