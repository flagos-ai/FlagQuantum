#!/usr/bin/env python3
"""Measure the frozen 1/2/4/8/16-rank MPS workload under one GPU reservation.

Run through the manual Scheduled hardware lane, which reserves the shared A800
pair. Each worker owns one process group; cleanup checks its PID start time and
never selects another campaign by a process-name pattern.
"""

from __future__ import annotations

import sys as _entry_sys
from pathlib import Path as _EntryPath

if __package__ in (None, ""):
    _entry_sys.path.insert(0, str(_EntryPath(__file__).resolve().parents[2]))


import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ci.run_multinode_watchdog import run_jobs  # noqa: E402
from tools.validation.multinode_launch_plan import import_check, ssh_argv  # noqa: E402


def _run(command: list[str], *, cwd: Path | None = None, timeout: int = 60) -> str:
    return subprocess.check_output(command, cwd=cwd, timeout=timeout, text=True).strip()


def _start_time(pid: int) -> str:
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def stop_worker(pid_file: Path) -> None:
    """Signal only a live process group with the recorded Linux start time."""
    if not pid_file.exists():
        return
    record = json.loads(pid_file.read_text())
    pid = int(record["pid"])
    try:
        if _start_time(pid) != record["start_time"] or os.getpgid(pid) != pid:
            raise RuntimeError("worker identity changed; refusing to signal it")
        os.killpg(pid, signal.SIGTERM)
        for _ in range(50):
            if not Path(f"/proc/{pid}").exists():
                break
            time.sleep(0.1)
        else:
            if _start_time(pid) == record["start_time"]:
                os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except FileNotFoundError:
        pass
    pid_file.unlink(missing_ok=True)


_TRAINING_PROFILES = {
    "recovery": "mps_training_recovery_v1.json",
    "defaults": "mps_training_defaults_v1.json",
    "exact": "mps_training_exact_v1.json",
}


def point_command(
    world: int,
    node: int,
    staging: Path,
    output: Path,
    address: str,
    port: int,
    *,
    transport_check: bool = False,
    training_series: bool = False,
    forward_series: bool = False,
    training_profile: str = "recovery",
) -> list[str]:
    """Keep circuit geometry fixed while varying only deployment topology."""
    if world not in (1, 2, 4, 8, 16) or node not in range(2 if world == 16 else 1):
        raise ValueError("unsupported series topology")
    local = min(world, 8)
    launch = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes",
        str(2 if world == 16 else 1),
        "--nproc-per-node",
        str(local),
        "--node-rank",
        str(node),
        "--master-addr",
        address,
        "--master-port",
        str(port),
    ]
    if transport_check:
        return [
            *launch,
            str(staging / "tests/distributed/mps_training_runtime.py"),
            "--backend",
            "nccl",
        ]
    if forward_series:
        return [
            *launch,
            str(staging / "benchmarks/mps_forward_strong_scaling.py"),
            "--output",
            str(output / f"world-{world}.json"),
        ]
    if training_series:
        manifest = _TRAINING_PROFILES[training_profile]
        return [
            *launch,
            str(staging / "benchmarks/internal/evidence/mps_training_acceptance.py"),
            "--recovery-protocol",
            str(staging / "benchmarks/manifests" / manifest),
            "--output",
            str(output / f"world-{world}.json"),
        ]
    return [
        *launch,
        str(staging / "benchmarks/mps_release_evidence.py"),
        "--role",
        "capacity-series-point",
        "--release-manifest",
        str(staging / "benchmarks/manifests/mps_release_v1.json"),
        "--local-world-size",
        str(local),
        "--node-count",
        str(2 if world == 16 else 1),
        "--premise",
        str(
            staging
            / "artifacts/benchmarks/local/mps_capacity_131072q_chi768_16xa800_repeat_complete_20260806.json"
        ),
        "--measurements",
        str(output / f"world-{world}.json"),
    ]


def _worker_pythonpath(staging: Path) -> str:
    """Resolve both the package and benchmark contract from this revision."""
    return os.pathsep.join((str(staging), str(staging / "benchmarks" / "src")))


def worker(args: argparse.Namespace) -> int:
    command = point_command(
        args.world,
        args.node,
        args.staging,
        args.output,
        args.address,
        args.port,
        transport_check=args.transport_check,
        training_series=args.training_series,
        forward_series=args.forward_series,
        training_profile=args.training_profile,
    )
    env = dict(
        os.environ,
        PYTHONPATH=_worker_pythonpath(args.staging),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES=",".join(str(i) for i in range(min(args.world, 8))),
        NCCL_SOCKET_IFNAME=args.interface,
        GLOO_SOCKET_IFNAME=args.interface,
        NCCL_DEBUG="INFO",
        NCCL_IB_DISABLE="0",
        NCCL_IB_HCA=args.infiniband_hcas,
        FQ_TEST_CHECKPOINT=str(args.output / "transport-checkpoint"),
        FLAGQUANTUM_MPS_P2P_TIMEOUT_SECONDS=str(args.timeout),
        TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    process = subprocess.Popen(
        command, cwd=args.staging, env=env, start_new_session=True
    )
    args.pid_file.write_text(
        json.dumps({"pid": process.pid, "start_time": _start_time(process.pid)})
    )
    try:
        return process.wait(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return 124
    finally:
        stop_worker(args.pid_file)
        process.wait(timeout=10)


def _inventory(peer: str | None = None) -> list[dict[str, str]]:
    command = [
        "nvidia-smi",
        "--query-gpu=uuid,name,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    if peer:
        command = ssh_argv(peer, command)
    rows = _run(command, timeout=20).splitlines()
    return [
        dict(
            zip(
                ("uuid", "name", "memory_mib", "utilization"),
                (v.strip() for v in row.split(",")),
                strict=True,
            )
        )
        for row in rows
    ]


def _checkout_staged_source(staging: Path, revision: str) -> None:
    # Creating the full tree on shared storage can take longer than a probe.
    # Keep the longer deadline local to setup, before any workers are started.
    _run(
        ["git", "-c", "checkout.workers=4", "checkout", "--detach", revision],
        cwd=staging,
        timeout=600,
    )
    if _run(["git", "rev-parse", "HEAD"], cwd=staging) != revision:
        raise RuntimeError("staged MPS source revision mismatch")
    _run([sys.executable, "-m", "compileall", "-q", str(staging)], timeout=600)


_PAIRED_ORDER = ("control-1", "candidate-1", "candidate-2", "control-2")


def _stage_revision(staging: Path, revision: str, peer_host: str) -> None:
    staging.mkdir(parents=True)
    _run(["git", "init", str(staging)])
    objects = subprocess.check_output(
        ["git", "rev-list", "--objects", "--no-walk", revision], cwd=ROOT, timeout=30
    )
    pack = subprocess.check_output(
        ["git", "pack-objects", "--stdout"], input=objects, cwd=ROOT, timeout=90
    )
    subprocess.run(
        ["git", "index-pack", "--stdin"],
        input=pack,
        cwd=staging,
        check=True,
        timeout=60,
    )
    (staging / ".git/shallow").write_text(revision + "\n")
    _checkout_staged_source(staging, revision)
    for peer in (None, peer_host):
        check = import_check(
            node=peer or "launch",
            staging=str(staging),
            python=sys.executable,
            peer_host=peer,
        )
        if not check.ok:
            raise SystemExit(str(check))


def _campaign_points(
    paired: bool,
) -> Iterator[tuple[int, bool, str]]:
    """Keep both orderings adjacent at each world size under one reservation."""
    yield 16, True, ""
    for world in (1, 2, 4, 8, 16):
        for label in _PAIRED_ORDER if paired else ("",):
            yield world, False, label


def _paired_identity(path: Path, commit: str, world: int) -> tuple[str, ...]:
    """Reject incomplete recovery, stale sources or a changed device ordering."""
    point = json.loads(path.read_text())
    devices = tuple(str(rank["device_uuid"]) for rank in point["ranks"])
    if (
        point["source"]["code_version"] != commit
        or point["source"]["dirty"]
        or point["status"] != "completed"
        or not point["recovery_passed"]
        or point["world_size"] != world
        or len(devices) != world
        or len(set(devices)) != world
        or any(device in ("", "None") for device in devices)
    ):
        raise ValueError(f"invalid paired MPS measurement at {path}")
    return (
        point["protocol_canonical_sha256"],
        point["torch"],
        point["cuda_runtime"],
        *devices,
    )


@contextmanager
def _comparison_python() -> Iterator[str]:
    """Keep optional cuQuantum wheels out of the shared training interpreter."""
    with tempfile.TemporaryDirectory(prefix="fq-forward-") as tmp:
        subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages", tmp],
            check=True,
            timeout=90,
        )
        python = str(Path(tmp) / "bin" / "python")
        install_env = os.environ.copy()
        if index := os.getenv("FORWARD_PYPI_INDEX"):
            install_env["PIP_INDEX_URL"] = index
        subprocess.run(
            [
                python,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--only-binary=:all:",
                "--retries",
                "1",
                "--timeout",
                "45",
                "cuquantum-python-cu13==26.12.0",
            ],
            check=True,
            env=install_env,
            # Cold CUDA wheel downloads can exceed 10 minutes on the reserved pair.
            timeout=2700,
        )
        yield python


def _idle_pair(peer: str, *, wait_seconds: int) -> list[list[dict[str, str]]]:
    """Wait only for transient use, never for a malformed reservation."""
    deadline = time.monotonic() + wait_seconds
    while True:
        inventory = [_inventory(), _inventory(peer)]
        if any(len(node) != 8 for node in inventory):
            raise SystemExit("the reserved pair must contain eight GPUs per host")
        busy = [
            [
                i
                for i, gpu in enumerate(node)
                if int(gpu["memory_mib"]) > 256 or int(gpu["utilization"])
            ]
            for node in inventory
        ]
        if not any(busy):
            return inventory
        print(f"Busy GPU indices by host: {busy}", flush=True)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SystemExit("the reserved pair must contain sixteen idle GPUs")
        time.sleep(min(30, remaining))


@contextmanager
def _record_digests(output: Path, revision: str) -> Iterator[None]:
    """Keep completed scaling evidence even if a later comparison raises."""
    try:
        yield
    finally:
        digests = {
            str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in output.rglob("*")
            if p.is_file() and p != output / "raw-digests.json"
        }
        (output / "raw-digests.json").write_text(
            json.dumps({"commit": revision, "sha256": digests}, indent=2) + "\n"
        )


def campaign(args: argparse.Namespace) -> int:
    if not args.staging.name.startswith("fq-mps-capacity-") or args.staging.exists():
        raise SystemExit(
            "use a fresh fq-mps-capacity-* directory on the shared filesystem"
        )
    if _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT):
        raise SystemExit("capacity measurements require committed, clean source")
    revision = _run(["git", "rev-parse", "HEAD"], cwd=ROOT)
    inventory = _idle_pair(args.peer, wait_seconds=300 if args.forward_series else 0)
    args.output.mkdir(parents=True, exist_ok=False)
    paired = args.training_profile == "exact-paired"
    _stage_revision(args.staging, revision, args.peer)
    control = args.staging.with_name(args.staging.name + "-control")
    if paired:
        _stage_revision(control, args.paired_control, args.peer)
        for path in (
            "benchmarks/manifests/mps_training_exact_v1.json",
            "benchmarks/internal/evidence/mps_training_acceptance.py",
            "benchmarks/internal/evidence/mps_training_recovery.py",
        ):
            if (args.staging / path).read_bytes() != (control / path).read_bytes():
                raise RuntimeError(f"paired MPS workload differs at {path}")
    (args.output / "inventory.json").write_text(
        json.dumps(
            {
                "commit": revision,
                "hosts": inventory,
                **(
                    {"control_commit": args.paired_control, "order": _PAIRED_ORDER}
                    if paired
                    else {}
                ),
                "launch_address": args.address,
                "peer": args.peer,
                "cuda_allocator_policy": "expandable_segments:True",
                "infiniband_hcas": args.infiniband_hcas,
                "p2p_timeout_seconds": args.timeout,
                "capacity_site_kernels": (
                    None
                    if args.training_series or args.forward_series
                    else "explicit_compiled_from_frozen_workload_body"
                ),
                "campaign": (
                    f"training_{args.training_profile}"
                    if args.training_series
                    else "forward" if args.forward_series else "capacity"
                ),
                "topology": [
                    _run(["nvidia-smi", "topo", "-m"]),
                    _run(ssh_argv(args.peer, ["nvidia-smi", "topo", "-m"])),
                ],
            },
            indent=2,
        )
        + "\n"
    )
    failed_points = []
    identities: dict[int, tuple[str, ...]] = {}
    for world, transport_check, label in _campaign_points(paired):
        baseline = label.startswith("control-")
        staging = control if baseline else args.staging
        commit = args.paired_control if baseline else revision
        output = args.output / label
        output.mkdir(exist_ok=True)
        profile = "exact" if paired else args.training_profile
        point = "transport-check" if transport_check else f"world-{world}"
        stop = threading.Event()
        log = output / f"{point}-telemetry.jsonl"

        def monitor(
            stop: threading.Event = stop,
            world: int = world,
            log: Path = log,
            point: str = point,
        ) -> None:
            while not stop.is_set():
                try:
                    sample = {
                        "time": time.time(),
                        "phase": point,
                        "world_size": world,
                        "hosts": [_inventory(), _inventory(args.peer)],
                    }
                    with log.open("a") as stream:
                        stream.write(json.dumps(sample) + "\n")
                    print(json.dumps(sample), flush=True)
                except (subprocess.SubprocessError, OSError) as exc:
                    print(f"telemetry failed: {exc}", flush=True)
                stop.wait(30)

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        jobs: list[dict[str, Any]] = []
        for node in range(2 if world == 16 else 1):
            pid_file = output / f"{point}-node-{node}.pid"
            base = [
                sys.executable,
                str(staging / "tools/validation/run_mps_capacity_series.py"),
            ]
            command = [
                *base,
                "--worker",
                "--staging",
                str(staging),
                "--output",
                str(output),
                "--world",
                str(world),
                "--node",
                str(node),
                "--pid-file",
                str(pid_file),
                "--address",
                args.address,
                "--port",
                str(args.port + world),
                "--interface",
                args.interface,
                "--timeout",
                str(args.timeout),
                "--infiniband-hcas",
                args.infiniband_hcas,
                *(["--transport-check"] if transport_check else []),
                *(["--forward-series"] if args.forward_series else []),
                *(
                    ["--training-series", "--training-profile", profile]
                    if args.training_series
                    else []
                ),
            ]
            cleanup = [*base, "--stop-worker", "--pid-file", str(pid_file)]
            if node:
                command, cleanup = ssh_argv(args.peer, command), ssh_argv(
                    args.peer, cleanup
                )
            jobs.append(
                {
                    "name": f"node-{node}",
                    "command": command,
                    "cwd": str(staging),
                    "cleanup_command": cleanup,
                }
            )
        (output / f"{point}-launch.json").write_text(
            json.dumps({"commit": commit, "world_size": world, "jobs": jobs}, indent=2)
            + "\n"
        )
        try:
            if len(jobs) == 1:
                with (output / f"{point}.log").open("w") as stream:
                    result = subprocess.run(
                        jobs[0]["command"],
                        cwd=staging,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        timeout=args.timeout + 30,
                        check=False,
                    )
                passed = result.returncode == 0
            else:
                report = run_jobs(
                    jobs,
                    output_dir=output / f"{point}-logs",
                    timeout_seconds=args.timeout + 30,
                )
                (output / f"{point}-watchdog.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
                passed = report["reason"] == "completed"
        finally:
            stop.set()
            for job in jobs:
                subprocess.run(job["cleanup_command"], timeout=30, check=True)
            watcher.join(timeout=45)
        if paired and passed and not transport_check:
            path = output / f"world-{world}.json"
            try:
                identity = _paired_identity(path, commit, world)
                if identities.setdefault(world, identity) != identity:
                    raise ValueError(f"paired workload or devices changed at {path}")
            except (OSError, KeyError, TypeError, ValueError) as exc:
                print(f"paired validation failed: {exc}", flush=True)
                passed = False
        if args.training_series and not transport_check:
            (output / f"world-{world}-outcome.json").write_text(
                json.dumps(
                    {
                        "world_size": world,
                        "status": "completed" if passed else "failed",
                        "note": "worker exit status; inspect retained rank records, logs and watchdog for OOM or timeout classification",
                    },
                    indent=2,
                )
                + "\n"
            )
        if not passed and args.training_series and not transport_check:
            failed_points.append(world)
            continue
        if not passed:
            raise SystemExit(
                f"{point} failed; retain all logs and diagnose before retry"
            )
    with _record_digests(args.output, revision):
        if args.forward_series:
            # Run the single-device comparators on the same GPU as world one.
            # Keep the fixed scaling suite and the small dense suite separate.
            with _comparison_python() as python:
                for driver, extra in (
                    ("mps_forward_comparison", []),
                    ("mps_cuquantum_forward", ["--profile", "default"]),
                ):
                    with (args.output / f"{driver}.log").open("w") as log_file:
                        result = subprocess.run(
                            [
                                python,
                                "-m",
                                f"benchmarks.{driver}",
                                "--source-revision",
                                revision,
                                "--output",
                                str(args.output / f"{driver}.json"),
                                *extra,
                            ],
                            cwd=args.staging,
                            stdout=log_file,
                            stderr=subprocess.STDOUT,
                            env=dict(
                                os.environ,
                                CUDA_VISIBLE_DEVICES="0",
                                PYTHONDONTWRITEBYTECODE="1",
                                PYTHONPATH=_worker_pythonpath(args.staging),
                                OMP_NUM_THREADS="1",
                                OPENBLAS_NUM_THREADS="1",
                                MKL_NUM_THREADS="1",
                                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                            ),
                            timeout=args.timeout,
                            check=False,
                        )
                    if result.returncode:
                        print(f"{driver} failed, inspect its log", flush=True)
                        failed_points.append(1)
    return 1 if failed_points else 0


def main() -> int:
    def interrupted(signum: int, frame: Any) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--peer", default="jp-a800-171")
    parser.add_argument("--address", default="10.1.15.172")
    parser.add_argument("--port", type=int, default=29640)
    parser.add_argument("--interface", default="ens22f0")
    parser.add_argument(
        "--infiniband-hcas",
        default="mlx5_101,mlx5_102,mlx5_103,mlx5_104,mlx5_105,mlx5_106,mlx5_107,mlx5_108",
    )
    parser.add_argument("--transport-check", action="store_true")
    campaign_kind = parser.add_mutually_exclusive_group()
    campaign_kind.add_argument("--training-series", action="store_true")
    campaign_kind.add_argument("--forward-series", action="store_true")
    parser.add_argument(
        "--training-profile",
        choices=(*_TRAINING_PROFILES, "exact-paired"),
        default="recovery",
    )
    parser.add_argument("--paired-control")
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--stop-worker", action="store_true")
    parser.add_argument("--pid-file", type=Path)
    parser.add_argument("--world", type=int)
    parser.add_argument("--node", type=int)
    args = parser.parse_args()
    if args.training_profile != "recovery" and not args.training_series:
        parser.error("--training-profile requires --training-series")
    if (args.worker or args.stop_worker) and args.pid_file is None:
        parser.error("workers require --pid-file")
    if not args.stop_worker and (args.staging is None or args.output is None):
        parser.error("--staging and --output are required")
    if args.training_profile == "exact-paired":
        if not re.fullmatch("[0-9a-f]{40}", args.paired_control or ""):
            parser.error("exact-paired requires --paired-control with a full SHA")
    elif args.paired_control is not None:
        parser.error("--paired-control requires the exact-paired profile")
    if args.worker and args.training_profile == "exact-paired":
        parser.error("paired measurements must be scheduled by the campaign")
    if args.worker and (args.world is None or args.node is None):
        parser.error("workers require --world and --node")
    if args.stop_worker:
        stop_worker(args.pid_file)
        return 0
    if args.worker:
        return worker(args)
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
