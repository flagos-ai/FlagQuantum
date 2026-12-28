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
    reverse,
    reverse_observables,
)

BASE = "94cdbaaab30542643b8bad35b92075726251337d"
PATCH = "24db57d69fdb75bd15e27759dcda1a941d503edc"
BASE_HASH = "84431ba04f09f0878418a8c63b559b915951b7b2e9f9dbd23017d1adf1d6a159"
PATCH_HASH = "cc867363af0acc75c5d46a2ea5beceae9cc2a2f773f42875330e708297ef35fc"


def executors(control: Path) -> dict[str, Any]:
    """Load the verified parent scan alongside the candidate on each rank."""
    for path, expected in (
        (control, BASE_HASH),
        (
            Path(identity_replay.__file__),
            "e3e734b4aba80d456b18668900685ba12ffc7dae882968cfeec558ed13524356",
        ),
        (Path(reverse_observables.__file__), PATCH_HASH),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"source mismatch at {path}")
    spec = importlib.util.spec_from_file_location(
        reverse_observables.__package__ + "._control", control
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("missing control")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return {"base": module, "patch": reverse_observables}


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
    for rung in producer._speed_ladder(speed):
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
        identity_replay._capture.cache_clear()
        if gpu:
            torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device) if gpu else 0
        for i, key in enumerate(order + ["base", "patch"]):
            audit = i >= len(order)
            reverse.mps_expectation_and_adjoints = modules[
                key
            ].mps_expectation_and_adjoints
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
                svd_driver=str(contract["svd_driver"]) if gpu else None,
                reverse_checkpoint_policy=records.MPSReverseCheckpointPolicy(
                    max_saved_bytes=budget
                ),
                record_parameter_gradients=audit,
            )
            if gpu:
                torch.cuda.synchronize(device)
            elapsed = (perf_counter() - start) * 1000
            peak = torch.cuda.max_memory_allocated(device) if gpu else 0
            timing = torch.tensor([elapsed, peak], dtype=torch.float64, device=device)
            dist.all_reduce(timing, op=dist.ReduceOp.MAX)
            if audit:
                step = result.steps[0]
                data = (
                    step.loss,
                    step.parameter_gradients,
                    step.parameter_values,
                    step.objective_execution,
                    step.largest_realized_bond,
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
                )
            else:
                times[key].append(timing[0].item())
                peaks[key] = max(peaks.get(key, 0), int(timing[1].item()))
            del result, circuit, params
        a, b = checks["base"], checks["patch"]

        def readings(result: dict[str, Any]) -> list[float]:
            return [*result["losses"], *(v for _, v in result["gradients"])]

        if any(a[k] != b[k] for k in ("values", "route", "bond")) or not all(
            math.isclose(u, v, abs_tol=1e-6, rel_tol=1e-5)
            for u, v in zip(readings(a), readings(b), strict=True)
        ):
            raise ValueError(f"loss or gradient mismatch at {n}: {checks}")
        medians = {k: statistics.median(v[2:] if gpu else v) for k, v in times.items()}
        info = identity_replay._capture.cache_info()
        usage: list[Any] = [None] * world
        dist.all_gather_object(
            usage,
            (
                info.hits,
                info.misses,
                torch.cuda.memory_allocated(device) - before if gpu else 0,
            ),
        )
        points.append(
            dict(
                n=n,
                cap=cap,
                replay_stats=usage,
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
            generator = torch.Generator(device=device).manual_seed(198)
            for direction in (False, True):
                checks = []
                for _ in range(2):
                    data = (
                        torch.randn(
                            33,
                            2,
                            4,
                            2,
                            4,
                            generator=generator,
                            device=device,
                            dtype=torch.complex64,
                        )
                        / 3
                    )
                    first, *sites = data.unbind()
                    actual = identity_replay._replay_identity_block(
                        first[:, :, 0, :].contiguous(), sites, from_right=direction
                    )
                    if actual is None:
                        raise RuntimeError("CUDA replay declined")
                    checks.append(
                        (actual, identity_replay._transfer_block(data, direction))
                    )
                for actual, expected in checks:
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-8)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
