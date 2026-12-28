"""Paired single-step measurement on the matched-speed MPS shapes."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
import torch.distributed as dist

import benchmarks.mps_release_evidence as producer
import flagquantum.experimental.distributed as fqxd
from flagquantum.runtime.executors.mps import (
    identity_replay,
    records,
    reverse_observables,
)

BASE = "91d4f17068ee6eb345c3ffddacfaf33c98bd2704"
PATCH = "bfbc9011a46ef4a265e9945ba1eb08873183b969"
BASE_HASH = "e3e734b4aba80d456b18668900685ba12ffc7dae882968cfeec558ed13524356"
PATCH_HASH = "ddc4ceaa5f771e71d0e090dc3112e3b959f5dbe8ff310902d6c3389eb13399a5"


def executors(control: Path) -> dict[str, Any]:
    """Load the verified parent scan alongside the candidate on each rank."""
    for path, expected in (
        (control, BASE_HASH),
        (Path(identity_replay.__file__), PATCH_HASH),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"source mismatch at {path}")
    spec = importlib.util.spec_from_file_location(
        identity_replay.__package__ + "._control", control
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("missing control")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return {"base": module, "patch": identity_replay}


def verify_refresh(device: torch.device) -> None:
    generator = torch.Generator(device=device).manual_seed(102)
    for direction in (False, True):
        for length in (32, 8, 17, 24, 27, 9, 31):
            checks = []
            for _ in range(2):
                data = (
                    torch.randn(
                        length + 1,
                        2,
                        4,
                        2,
                        4,
                        device=device,
                        dtype=torch.complex64,
                        generator=generator,
                    )
                    / 3
                )
                first, *sites = data.transpose(2, 4).unbind()
                env = first[:, :, 0, :].contiguous()
                actual = identity_replay.transfer_identity_run(
                    env, sites, from_right=direction
                )
                expected = env
                for site in sites:
                    expected = identity_replay.transfer_identity_environment(
                        expected, site, from_right=direction
                    )
                checks.append((actual, expected))
            for actual, expected in checks:
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-7)


def measure(output: Path, device: torch.device) -> None:
    rank, world = dist.get_rank(), dist.get_world_size()
    modules = executors(output.parent / "control_scan.py")
    switches = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(("FQ_MPS_", "FQ_TRITON_MPS_"))
    }
    if switches:
        raise ValueError(f"unexpected overrides: {sorted(switches)}")
    path = Path("benchmarks/manifests/mps_release_v1.json")
    manifest = producer._load_frozen_manifest(path)
    contract, speed = manifest["capacity_workload"], manifest["speed_workload"]
    gpu = device.type == "cuda"
    uuid = str(torch.cuda.get_device_properties(device).uuid) if gpu else f"cpu-{rank}"
    uuids: list[Any] = [None] * world
    dist.all_gather_object(uuids, uuid)
    if len(set(uuids)) != world:
        raise RuntimeError("duplicate devices")
    order = ["base", "patch", "patch", "base"] + (
        ["base", "patch", "patch", "base", "patch", "base", "base", "patch"] * 2
        + ["base", "patch", "patch", "base"]
        if gpu
        else []
    )
    points = []
    for rung, driver in [
        (r, d)
        for r in producer._speed_ladder(speed)
        for d in ("gesvd", str(contract["svd_driver"]))
    ]:
        n, cap = int(rung["n_sites"]), int(rung["trained_max_bond"])
        if not gpu and n > 512:
            continue
        work = producer._frozen_workload_at(contract, n, cap)
        initial = work.rank_owned_initial_mps(n, cap, device)
        budget = work.reverse_checkpoint_capacity_bytes(
            work.logical_mps_bytes(n, cap), world
        )
        times: dict[str, list[float]] = {k: [] for k in modules}
        checks: dict[str, Any] = {}
        peaks: dict[str, int] = {}
        phases: dict[str, list[list[float]]] = {k: [] for k in modules}
        for module in modules.values():
            module._capture.cache_clear()
        if gpu:
            torch.cuda.synchronize(device)
        for i, key in enumerate(order + ["base", "patch"]):
            audit = i >= len(order)
            reverse_observables.transfer_identity_run = modules[
                key
            ].transfer_identity_run
            params = work.frozen_parameters(device)
            circuit = work.workload(params)
            dist.barrier()
            if gpu:
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            start = perf_counter()
            result = fqxd.train_distributed_mps(
                circuit,
                steps=producer._ladder_steps(speed),
                observable={n // 2: "z"},
                optimizer=str(contract["optimizer"]),
                lr=float(contract["learning_rate"]),
                device=device,
                max_bond=cap,
                gradient_policy=str(contract["gradient_policy"]),
                gradient_tolerance=float(contract["truncation_error_budget"]),
                initial_mps_tensors=initial,
                initial_mps_left_canonical=bool(contract["initial_mps_left_canonical"]),
                canonicalization_policy=str(contract["canonicalization_policy"]),
                svd_driver=driver,
                reverse_checkpoint_policy=records.MPSReverseCheckpointPolicy(
                    max_saved_bytes=budget
                ),
                record_parameter_gradients=audit,
            )
            if gpu:
                torch.cuda.synchronize(device)
            elapsed = (perf_counter() - start) * 1000
            peak = torch.cuda.max_memory_allocated(device) if gpu else 0
            step = result.steps[0]
            timing = torch.tensor(
                [
                    elapsed,
                    peak,
                    1000 * step.forward_seconds,
                    1000 * step.reverse_seconds,
                    1000 * step.optimizer_seconds,
                ],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(timing, op=dist.ReduceOp.MAX)
            if audit:
                info = modules[key]._capture.cache_info()
                before = torch.cuda.memory_allocated(device) if gpu else 0
                modules[key]._capture.cache_clear()
                freed = before - torch.cuda.memory_allocated(device) if gpu else 0
                data = (
                    step.loss,
                    step.parameter_gradients,
                    step.parameter_values,
                    step.objective_execution,
                    step.largest_realized_bond,
                    step.dynamic_metadata_broadcasts,
                    (
                        step.truncated_splits,
                        step.discarded_weight,
                        step.tape_memory_bytes,
                    ),
                    step.layer_halo_message_count,
                    (info.hits, info.misses, freed),
                )
                gathered: list[Any] = [None] * world
                dist.all_gather_object(gathered, data)
                gradients = sorted(pair for row in gathered for pair in row[1])
                values = sorted(pair for row in gathered for pair in row[2])
                if any(
                    [k for k, _ in pairs] != list(range(31))
                    or not all(math.isfinite(v) for _, v in pairs)
                    for pairs in (gradients, values)
                ):
                    raise ValueError("missing or invalid parameters")
                checks[key] = dict(
                    losses=[row[0] for row in gathered],
                    gradients=gradients,
                    values=values,
                    route=[row[3] for row in gathered],
                    bond=max(row[4] for row in gathered),
                    metadata=[row[5] for row in gathered],
                    truncation=[row[6] for row in gathered],
                    halos=[row[7] for row in gathered],
                    cache=[row[8] for row in gathered],
                )
            else:
                phases[key].append(timing[2:].tolist())
                times[key].append(timing[0].item())
                peaks[key] = max(peaks.get(key, 0), int(timing[1].item()))
            del result, circuit, params
        a, b = checks["base"], checks["patch"]

        def readings(result: dict[str, Any]) -> list[float]:
            return [*result["losses"], *(v for _, v in result["gradients"])]

        if any(
            a[k] != b[k] for k in ("values", "route", "bond", "truncation")
        ) or not all(
            math.isclose(u, v, abs_tol=1e-6, rel_tol=1e-5)
            for u, v in zip(readings(a), readings(b), strict=True)
        ):
            raise ValueError(f"loss or gradient mismatch at {n}: {checks}")
        medians = {k: statistics.median(v[2:] if gpu else v) for k, v in times.items()}
        points.append(
            dict(
                n=n,
                cap=cap,
                driver=driver,
                phases_ms=phases,
                samples_ms=times,
                median_ms=medians,
                checks=checks,
                peak_bytes=peaks,
                topology=work.topology_fingerprint(),
            )
        )
        if rank == 0:
            print(world, n, medians, flush=True)
    if rank == 0:
        row = dict(
            source=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            base=BASE,
            patch=PATCH,
            torch=str(torch.__version__),
            backend=dist.get_backend(),
            world=world,
            uuids=uuids,
            flags=switches,
            manifest=hashlib.sha256(path.read_bytes()).hexdigest(),
            order=order,
            points=points,
        )
        output.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = torch.device("cpu" if args.cpu else f"cuda:{os.environ['LOCAL_RANK']}")
    if not args.cpu:
        torch.cuda.set_device(device)
    dist.init_process_group("gloo" if args.cpu else "nccl")
    try:
        measure(args.output, device)
        if not args.cpu:
            verify_refresh(device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
