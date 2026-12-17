"""Run the native FQLink peer on two explicitly selected SSH hosts."""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import statistics
import subprocess
from contextlib import ExitStack
from dataclasses import dataclass
from ipaddress import IPv6Address
from typing import IO

from flagquantum.compute.realtime import function_id

DEVICE_MODES = ("device", "vram")


@dataclass(frozen=True)
class Peer:
    host: str
    executable: str
    device: str
    gpu: int
    gid_index: int

    def command(self, role: str, memory: str, samples: int) -> list[str]:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", self.host):
            raise ValueError("expected an SSH config alias")
        if (
            not self.executable.startswith("/")
            or self.gpu < 0
            or not 0 <= self.gid_index <= 255
        ):
            raise ValueError("invalid executable, GPU or GID index")
        remote = shlex.join(
            [
                "timeout",
                "90",
                "env",
                "MLX5_SCATTER_TO_CQE=0",
                f"CUDA_VISIBLE_DEVICES={self.gpu}",
                self.executable,
                role,
                memory,
                self.device,
                str(self.gid_index),
                str(samples),
                str(function_id("echo")),
                str(function_id("majority_decode")),
            ]
        )
        return [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=2",
            self.host,
            remote,
        ]


def _endpoint(stream: IO[str]) -> str:
    parts = stream.readline(128).split()
    if len(parts) != 2 or not 0 < int(parts[1]) <= 0xFFFFFF:
        raise ValueError("invalid or missing queue pair")
    return f"{IPv6Address(parts[0])} {int(parts[1])}"


def _verify_completion(line: str, memory: str, samples: int) -> None:
    expected = f"ok {memory} {samples}"
    if memory in DEVICE_MODES:
        expected += f" {samples + 64} {samples + 64}"
    if line.strip() != expected:
        raise RuntimeError("peer failed RPC verification or completion")


def _report(memory: str, samples: int, times: list[int]) -> dict[str, object]:
    if len(times) != samples or not times or min(times) <= 0:
        raise ValueError("incomplete or invalid RTT data")
    handlers = {
        name: statistics.median(times[i::2])
        for i, name in enumerate(("echo", "majority_vote"))
        if i < samples
    }
    times.sort()
    return {
        "scope": "two_peer_rpc",
        "transport": "verbs_rc_send_recv",
        "memory": "gpu" if memory in DEVICE_MODES else memory,
        "mode": memory,
        "queue_storage": {"vram": "gpu", "device": "mapped_host"}.get(memory, "host"),
        "queue_owner": "gpu" if memory in DEVICE_MODES else "cpu",
        "gpu_memory_registered": memory in ("gpu", *DEVICE_MODES),
        "host_posts_and_polls": memory not in DEVICE_MODES,
        "hardware_feedback": False,
        "slot_bytes": 64,
        "handler_median_ns": handlers,
        "clock": "gpu_globaltimer" if memory in DEVICE_MODES else "client_steady_clock",
        "payload_bytes": 1,
        "samples": samples,
        "warmup": 64,
        "jitter_stddev_ns": statistics.pstdev(times),
        "latency_ns": {
            f"p{p}": times[math.ceil(p * samples / 100) - 1]
            for p in (50, 99, 99.9, 100)
        },
    }


def measure(client: Peer, server: Peer, memory: str, samples: int) -> dict[str, object]:
    """Exchange only QP setup, barriers and final timing data over SSH."""
    if (
        client.host == server.host
        or memory not in ("host", "gpu", *DEVICE_MODES)
        or not 1 <= samples <= 100000
    ):
        raise ValueError(
            "require distinct hosts, host/gpu/device/vram mode and 1..100000 samples"
        )
    with ExitStack() as stack:
        workers = []
        outputs: list[IO[str]] = []
        for role, peer in (("client", client), ("server", server)):
            proc = stack.enter_context(
                subprocess.Popen(
                    peer.command(role, memory, samples),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            stack.callback(proc.terminate)
            if proc.stdout is None or proc.stdin is None:
                raise RuntimeError("missing peer control pipe")
            workers.append(proc)
            outputs.append(proc.stdout)
        endpoints = [_endpoint(stream) for stream in outputs]
        for worker, endpoint in zip(workers, reversed(endpoints), strict=True):
            print(endpoint, file=worker.stdin, flush=True)
        if any(stream.readline().strip() != "ready" for stream in outputs):
            raise RuntimeError("peer setup failed")
        for worker in reversed(workers):
            print("go", file=worker.stdin, flush=True)
        for stream in outputs:
            _verify_completion(stream.readline(), memory, samples)
        times = [int(outputs[0].readline()) for _ in range(samples)]
        if any(worker.wait(timeout=10) for worker in workers):
            raise RuntimeError("peer exited unsuccessfully")
        report = _report(memory, samples, times)
        if memory in DEVICE_MODES:
            report["verified_device_completions_per_peer"] = {
                "send": samples + 64,
                "receive": samples + 64,
            }
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("client", "server"):
        parser.add_argument(
            "--" + role,
            required=True,
            nargs=5,
            metavar=("SSH", "BINARY", "NIC", "GPU", "GID"),
        )
    parser.add_argument(
        "--memory", choices=("host", "gpu", *DEVICE_MODES), required=True
    )
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()

    def peer(values: list[str]) -> Peer:
        host, path, device, gpu, index = values
        return Peer(host, path, device, int(gpu), int(index))

    print(
        json.dumps(
            measure(peer(args.client), peer(args.server), args.memory, args.samples),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
