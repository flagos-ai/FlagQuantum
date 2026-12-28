"""Paired sparse scan measurement on the matched-speed MPS shapes."""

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
    records,
    reverse,
    state,
)

BASE = "90bb207776ad4ceaa2b1fc39259202228aea7bf7"
PATCH = "d94227f1eff6258bdc3e4012c969789ea62852be"
BASE_HASH = "66a88b012d36036739d400fefec994dcbebc759dc5fb905e76901b173bd49e33"
PATCH_HASH = "9ac4516c9a80f7e33b6ca7933b5249a407aa8e49e344272afb80284682ac0333"


def load_control(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(
        reverse.__package__ + "." + path.stem, path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("missing control")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def executors(control: Path) -> dict[str, Any]:
    for path, expected in ((control, BASE_HASH), (Path(state.__file__), PATCH_HASH)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"source mismatch at {path}")
    old = load_control(control)
    old.RankOwnedMPSState = state.RankOwnedMPSState
    old.ReverseMPSInitialization = state.ReverseMPSInitialization
    return {
        "base": old.initialize_reverse_mps_state,
        "patch": state.initialize_reverse_mps_state,
    }


def trace_init(fn: Any, counts: list[int]) -> Any:
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        result = fn(*args, **kwargs)
        counts.append(
            sum(t.storage_offset() == 0 for t in result.state.local_tensors.values())
        )
        return result

    return wrapped


def measure(output: Path, device: torch.device) -> None:
    rank, world = dist.get_rank(), dist.get_world_size()
    modules = executors(output.parent / "control_state.py")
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
        for generated in (False, True):
            initial = None if generated else work.rank_owned_initial_mps(n, cap, device)
            budget = work.reverse_checkpoint_capacity_bytes(
                work.logical_mps_bytes(n, cap), world
            )
            times: dict[str, list[float]] = {k: [] for k in modules}
            checks: dict[str, Any] = {}
            last_steps: dict[str, list[float]] = {k: [] for k in modules}
            peaks: dict[str, int] = {}
            for i, key in enumerate(order + ["base", "patch"]):
                audit = i >= len(order)
                counts: list[int] = []
                reverse.initialize_reverse_mps_state = (
                    trace_init(modules[key], counts) if audit else modules[key]
                )
                params = work.frozen_parameters(device)
                circuit = work.workload(params)
                dist.barrier()
                if gpu:
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                start = perf_counter()
                if generated:
                    result = fqxd.train_distributed_mps(
                        circuit,
                        steps=3,
                        observable={n // 2: "z"},
                        device=device,
                        record_parameter_gradients=audit,
                    )
                else:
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
                        initial_mps_left_canonical=bool(
                            contract["initial_mps_left_canonical"]
                        ),
                        canonicalization_policy=str(
                            contract["canonicalization_policy"]
                        ),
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
                timing = torch.tensor(
                    [elapsed, peak, result.steps[-1].end_to_end_seconds * 1000],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(timing, op=dist.ReduceOp.MAX)
                if audit:
                    diagnostics = []
                    if len(counts) != len(result.steps):
                        raise ValueError("initializer count")
                    for step, count in zip(result.steps, counts, strict=True):
                        data = (
                            step.loss,
                            step.parameter_gradients,
                            step.parameter_values,
                            step.objective_execution,
                            step.largest_realized_bond,
                            result.checkpoint_contract_fingerprint,
                            count,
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
                        diagnostics.append(
                            dict(
                                losses=[row[0] for row in gathered],
                                gradients=gradients,
                                values=values,
                                route=[row[3] for row in gathered],
                                bond=max(row[4] for row in gathered),
                                fingerprints=[row[5] for row in gathered],
                                storage_starts=[row[6] for row in gathered],
                                execution=result.site_kernel_execution,
                                policy=result.site_kernel_selection_reason,
                            )
                        )
                    checks[key] = diagnostics
                else:
                    times[key].append(timing[0].item())
                    last_steps[key].append(timing[2].item())
                    peaks[key] = max(peaks.get(key, 0), int(timing[1].item()))
                del result, circuit, params
            a, b = checks["base"], checks["patch"]

            if not generated and a != b:
                raise ValueError("supplied state fallback changed")
            if len(a) != (3 if generated else 1) or len(b) != len(a):
                raise ValueError("step count")
            if generated:
                # Only the eighth RXX pair touches the measured site.
                # Every other parameter acts on a disjoint component.
                for x, y in zip(a, b, strict=True):
                    if any(
                        x[k] != y[k]
                        for k in ("execution", "policy", "route", "fingerprints")
                    ):
                        raise ValueError("execution policy or checkpoint mismatch")
                    for entry in (x, y):
                        angle = entry["values"][23][1]
                        loss_error = max(
                            abs(v - math.cos(angle)) for v in entry["losses"]
                        )
                        gradient_error = max(
                            abs(v - (-math.sin(angle) if j == 23 else 0.0))
                            for j, v in entry["gradients"]
                        )
                        entry.update(
                            loss_error=loss_error, gradient_error=gradient_error
                        )
                        if loss_error > 1e-5 or gradient_error > 1e-6:
                            raise ValueError(
                                f"analytic disagreement at {n}: {loss_error}, {gradient_error}"
                            )
            if not all(math.isfinite(v) for item in a + b for v in item["losses"]):
                raise ValueError(
                    f"loss, gradients or checkpoint identity changed at {n}"
                )
            medians = {
                k: statistics.median(v[2:] if gpu else v) for k, v in times.items()
            }
            points.append(
                dict(
                    n=n,
                    cap=None if generated else cap,
                    generated=generated,
                    samples_ms=times,
                    last_step_ms=last_steps,
                    median_ms=medians,
                    checks=checks,
                    peak_bytes=peaks,
                    topology=work.topology_fingerprint(),
                )
            )
            if rank == 0:
                print(world, n, generated, medians, flush=True)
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
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
