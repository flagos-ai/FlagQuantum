"""Schedule a homogeneous CUDA batch before creating a torchrun group."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict
from importlib.machinery import PathFinder
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import flagquantum
from examples.training._unified_args import arguments
from flagquantum.runtime._placement_policy import DeviceLoad, choose_placement
from flagquantum.version import __version__


def inventory() -> list[DeviceLoad]:
    """Query only the caller's explicit UUID allowlist. Never expand a mask."""
    pool = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if not 1 <= len(pool) <= 2 or any(
        not re.fullmatch(
            r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", item
        )
        for item in pool
    ):
        raise ValueError("set CUDA_VISIBLE_DEVICES to one or two full GPU UUIDs")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=" + ",".join(pool),
            "--query-gpu=uuid,name,driver_version,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    devices = []
    for line in text.splitlines():
        uid, model, driver, free, load = map(str.strip, line.split(","))
        devices.append(DeviceLoad(uid, model, driver, int(free), int(load)))
    if sorted(d.uuid for d in devices) != sorted(pool):
        raise ValueError("device inventory disagrees with the GPU allowlist")
    return devices


def fingerprint(profile: dict) -> str:
    return hashlib.sha256(
        json.dumps(profile, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def history(
    folder: Path, profile: dict, now: float
) -> dict[int, tuple[list[float], list[float]]]:
    """Validate each receipt against the current profile with only sparse shots varied."""
    times: list[tuple[float, int, int, float]] = []
    keys: dict[int | None, str] = {}
    for path in folder.glob("*/receipt.json"):
        try:
            with path.open("rb") as f:
                r = json.loads(f.read(16384))
            if r["status"] != "verified":
                continue
            source = r["profile"]
            size = source["workflow"]["sparse_shots"]
            if size is not None and (type(size) is not int or not 1 <= size <= 65536):
                continue
            if size not in keys:
                keys[size] = fingerprint(
                    dict(profile, workflow=dict(profile["workflow"], sparse_shots=size))
                )
            if r["key"] != keys[size] or fingerprint(source) != keys[size]:
                continue
            stamp, width, seconds = r["finished"], r["width"], r["seconds"]
            if (
                type(width) is int
                and width in (1, 2)
                and type(stamp) in (int, float)
                and 0 <= now - stamp < 7 * 86400
                and type(seconds) in (int, float)
                and 0 < seconds <= 86400
            ):
                times.append((stamp, 1024 if size is None else size, width, seconds))
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            RecursionError,
        ):
            continue
    buckets: dict[int, tuple[list[float], list[float]]] = {}
    for _, shots, width, seconds in sorted(times):
        samples = buckets.setdefault(shots, ([], []))[width - 1]
        samples.append(seconds)
        del samples[:-5]
    return buckets


def verify(folder: Path, repeat: int, width: int, shots: int) -> None:
    for index in range(repeat):
        p = folder / str(index) if repeat > 1 else folder
        report = json.loads((p / "report.json").read_text())
        sparse = report["sparse_memory"]
        if not (
            report["placement"]["world_size"] == sparse["world_size"] == width
            and report["training"]["sharded"] is (width == 2)
            and report["placement"]["training_and_decoder"].startswith("cuda")
            and abs(report["verification"]["fidelity"] - 1) < 1e-6
            and hashlib.sha256((p / "verified.qasm").read_bytes()).hexdigest()
            == report["deployment"]["qasm_sha256"]
            and all(sparse["bases"][b]["shots"] == shots for b in ("x", "z"))
        ):
            raise ValueError("worker report disagrees with the launch request")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--cards", choices=("auto", "1", "2"), default="auto")
    parser.add_argument("workflow", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    if "RANK" in os.environ or "WORLD_SIZE" in os.environ:
        parser.error("run the scheduler outside torchrun")
    if opts.workflow[:1] != ["--"]:
        parser.error("pass unified workflow options after --")
    argv = opts.workflow[1:]
    args = arguments().parse_args(argv)
    if (
        args.output
        or args.device != "auto"
        or args.sparse_distance is None
        or args.repeat < 1
    ):
        parser.error(
            "supply a sparse plan and positive repeat count, leaving output and device to the scheduler"
        )
    shots = 1024 if args.sparse_shots is None else args.sparse_shots
    budget = 64 if args.sparse_workspace_mib is None else args.sparse_workspace_mib
    devices = inventory()
    # Resolving the full dotted name would import the decoder stack and Torch.
    decoder_path = Path(flagquantum.__file__).parent / "qec" / "decoders"
    native = PathFinder.find_spec("_sparse_osd", [str(decoder_path)])
    profile = dict(
        native=(
            hashlib.sha256(Path(native.origin).read_bytes()).hexdigest()
            if native and native.origin
            else None
        ),
        schema=1,
        workflow=vars(args),
        pool=sorted((d.uuid, d.model, d.driver) for d in devices),
        python=sys.version,
        torch=version("torch"),
        stim=version("stim"),
        framework=__version__,
        threads=os.environ.get("OMP_NUM_THREADS"),
        cwd=str(Path.cwd()),
    )
    key = fingerprint(profile)
    samples = history(opts.runs, profile, time.time())
    single, dual = samples.get(shots, ([], []))
    plan = choose_placement(
        devices,
        workspace_mib=budget,
        shots=shots,
        single=single,
        dual=dual,
        cards=opts.cards,
        history=samples,
    )
    width = len(plan.devices)
    folder = opts.runs / uuid4().hex
    folder.mkdir(parents=True)
    cmd = [sys.executable]
    if width == 2:
        cmd += [
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc-per-node=2",
            "--rdzv-backend=c10d",
            "--rdzv-endpoint=127.0.0.1:0",
            "--local-addr=127.0.0.1",
        ]
    cmd += [
        "-m",
        "examples.training.unified_runtime",
        *argv,
        "--device",
        "cuda",
        "--output",
        str(folder),
    ]
    with (folder / "stdout.log").open("w") as log:
        start = time.perf_counter()
        subprocess.run(
            cmd,
            check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(plan.devices)},
            stdout=log,
        )
        seconds = time.perf_counter() - start
    verify(folder, args.repeat, width, shots)
    predicted = plan.single_seconds if width == 1 else plan.dual_seconds
    receipt = dict(
        prediction_error_seconds=None if predicted is None else seconds - predicted,
        status="verified",
        key=key,
        finished=time.time(),
        width=width,
        seconds=seconds,
        decision=asdict(plan),
        load=[asdict(d) for d in devices],
        profile=profile,
        single=single,
        dual=dual,
    )
    temp = folder / "receipt.tmp"
    temp.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    temp.replace(folder / "receipt.json")
    print(folder, width, plan.reason, round(seconds, 3), flush=True)


if __name__ == "__main__":
    main()
