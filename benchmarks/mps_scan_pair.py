"""Paired single-step measurement on the matched-speed MPS shapes."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import socket
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import torch
import torch.distributed as dist

import benchmarks.mps_release_evidence as producer
import flagquantum.experimental.distributed as fqxd
from benchmarks.internal.evidence.mps_release_gate import load_manifest
from flagquantum.runtime.executors.mps import (
    identity_replay,
    records,
    reverse,
    state,
    training_engine,
)

BASE = "dccc01d2e5232c82d34d7997a33d15934a5eee8e"
PATCH = "88454a719729fffb9970b08d8dd8dc456f141c26"
HASHES = {
    "control_identity_replay.py": "c984facc8016d6c87deb22f70e7ad0fb70edfa84dd2a7537e5a4084d567d976d",
    "identity_replay.py": "cf88c3d2122a5f00a6a3c14056553c465acd22e146699eb9c03e61d27bf5b8ce",
    "control_state.py": "51c49b39cc14009a53e08789e1fdbdd0ff7c46844fba871732e03c31ea77ad49",
    "state.py": "51c49b39cc14009a53e08789e1fdbdd0ff7c46844fba871732e03c31ea77ad49",
    "control_reverse_observables.py": "2ad2d2f31f3eeb055f4da6bd2f08b6c21658d67f1a9b5015910365ab5bc9f91a",
    "reverse_observables.py": "f0b815d1207d20a54c27c371881e0b01f078cf28d6c1c7f76614dec0d6836a98",
    "control_reverse.py": "955b99fbd6deba34e143c954e5ff1dc6265cebb56ad868008c9bc9e5df04ede0",
    "reverse.py": "955b99fbd6deba34e143c954e5ff1dc6265cebb56ad868008c9bc9e5df04ede0",
}


def _load(control: Path, package: str) -> Any:
    spec = importlib.util.spec_from_file_location(package + "." + control.stem, control)
    if spec is None or spec.loader is None:
        raise RuntimeError("missing control")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def executors(folder: Path) -> dict[str, tuple[Any, Any, Any]]:
    current = Path(reverse.__file__).parent
    for name, expected in HASHES.items():
        path = (folder if name.startswith("control_") else current) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"source mismatch at {path}")
    replay, initial, obs, old = (
        _load(folder / f"control_{name}.py", reverse.__package__)
        for name in ("identity_replay", "state", "reverse_observables", "reverse")
    )
    obs.transfer_identity_run = replay.transfer_identity_run
    old.mps_expectation_and_adjoints = obs.mps_expectation_and_adjoints
    old.initialize_reverse_mps_state = initial.initialize_reverse_mps_state
    return {"base": (old, initial, replay), "patch": (reverse, state, identity_replay)}


def instrument(initial: Any, replay: Any, calls: list[int]) -> None:
    """Audit private copies and successful replays only outside timing."""
    clone = initial._clone_rank_owned_initial_tensors
    block = replay._replay_identity_block

    def snapshots(*args: Any, **kwargs: Any) -> Any:
        local, shapes = clone(*args, **kwargs)
        buffers = {t.data_ptr(): t.numel() * t.element_size() for t in local.values()}
        calls[0] += len(buffers)
        calls[1] += sum(buffers.values())
        return local, shapes

    def blocks(
        env: torch.Tensor, sites: list[torch.Tensor], *, from_right: bool
    ) -> Any:
        result = block(env, sites, from_right=from_right)
        if result is not None:
            calls[2] += 1
            if len(sites) == replay.BLOCK and all(t is sites[0] for t in sites):
                calls[3] += 1
            if len(sites) in (30, 31):
                if not all(t is sites[0] for t in sites):
                    raise RuntimeError("unexpected mixed prefix")
                calls[len(sites) - 26] += 1
            calls[6] += len(sites)
        return result

    initial._clone_rank_owned_initial_tensors = snapshots
    replay._replay_identity_block = blocks


def measure(output: Path, device: torch.device) -> None:
    rank, world = dist.get_rank(), dist.get_world_size()
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    modules = executors(output.parent)
    originals = {
        k: (initial._clone_rank_owned_initial_tensors, replay._replay_identity_block)
        for k, (_, initial, replay) in modules.items()
    }
    switches = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(("FQ_MPS_", "FQ_TRITON_MPS_"))
    }
    if switches:
        raise ValueError(f"unexpected overrides: {sorted(switches)}")
    path = Path("benchmarks/manifests/mps_release_v1.json")
    manifest = load_manifest(path)
    contract, speed = manifest["capacity_workload"], manifest["speed_workload"]
    gpu = device.type == "cuda"
    uuid = str(torch.cuda.get_device_properties(device).uuid) if gpu else f"cpu-{rank}"
    uuids: list[Any] = [None] * world
    dist.all_gather_object(uuids, uuid)
    placement: list[Any] = [None] * world
    dist.all_gather_object(
        placement,
        (socket.gethostname(), torch.cuda.get_device_name(device) if gpu else "cpu"),
    )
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
        modules["base"][2]._capture_regular.cache_clear()
        modules["base"][2]._capture_repeated.cache_clear()
        identity_replay._capture_regular.cache_clear()
        identity_replay._capture_repeated.cache_clear()
        if gpu:
            torch.cuda.synchronize(device)
        for i, key in enumerate(order + ["base", "patch"]):
            audit = i >= len(order)
            executor, initial_module, replay = modules[key]
            (
                initial_module._clone_rank_owned_initial_tensors,
                replay._replay_identity_block,
            ) = originals[key]
            calls = [0] * 7
            if audit:
                instrument(initial_module, replay, calls)
            params = work.frozen_parameters(device)
            circuit = work.workload(params)
            with patch.object(
                training_engine,
                "execute_torch_distributed_mps_reverse",
                executor.execute_torch_distributed_mps_reverse,
            ):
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
                    initial_mps_left_canonical=bool(
                        contract["initial_mps_left_canonical"]
                    ),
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
                    calls,
                    [float(p.detach().cpu()) for p in params.values()],
                    result.checkpoint_contract_fingerprint,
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
                    calls=[row[8] for row in gathered],
                    updates=[row[9] for row in gathered],
                    fingerprints=[row[10] for row in gathered],
                )
            else:
                phases[key].append(timing[2:].tolist())
                times[key].append(timing[0].item())
                peaks[key] = max(peaks.get(key, 0), int(timing[1].item()))
            del result, circuit, params
        a, b = checks["base"], checks["patch"]

        def readings(result: dict[str, Any]) -> list[float]:
            return [
                *result["losses"],
                *(v for _, v in result["gradients"]),
                *(v for row in result["updates"] for v in row),
            ]

        if any(
            a[k] != b[k]
            for k in (
                "values",
                "route",
                "bond",
                "truncation",
                "fingerprints",
                "metadata",
                "halos",
            )
        ) or not all(
            math.isclose(u, v, abs_tol=1e-6, rel_tol=1e-5)
            for u, v in zip(readings(a), readings(b), strict=True)
        ):
            raise ValueError(f"loss or gradient mismatch at {n}: {checks}")
        if (
            sum(row[0] for row in a["calls"]) != world + 12
            or sum(row[0] for row in b["calls"]) != world + 12
        ):
            raise ValueError("snapshot count mismatch")
        if gpu and n == 8192 and not sum(row[3] for row in b["calls"]):
            raise ValueError("repeated graph was not exercised")
        if gpu and n >= 1024 and not all(sum(r[j] for r in b["calls"]) for j in (4, 5)):
            raise ValueError("missing repeated prefixes")
        if gpu:
            torch.cuda.synchronize(device)
        released = {}
        for label, (_, _, kernel) in modules.items():
            allocated = torch.cuda.memory_allocated(device) if gpu else 0
            kernel._capture_regular.cache_clear()
            kernel._capture_repeated.cache_clear()
            if gpu:
                torch.cuda.synchronize(device)
            delta = allocated - torch.cuda.memory_allocated(device) if gpu else 0
            amount = torch.tensor(delta, device=device, dtype=torch.int64)
            dist.all_reduce(amount, op=dist.ReduceOp.MAX)
            released[label] = int(amount.item())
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
                released_bytes=released,
                topology=work.topology_fingerprint(),
            )
        )
        if rank == 0:
            print(world, n, medians, flush=True)
    if rank == 0:
        row = dict(
            source=source,
            hashes=HASHES,
            placement=placement,
            driver_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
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
