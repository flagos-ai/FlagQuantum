"""Device-resident controller and service microbenchmark for CUDA."""

from __future__ import annotations

import math
import statistics
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from flagquantum.compute.realtime import function_id


def _summarize(data: bytes, samples: int) -> dict[str, object]:
    """Read controller ticks and the duration of the entire measured batch."""
    if len(data) != (samples + 1) * 8:
        raise ValueError("incomplete GPU measurements")
    *times, elapsed = struct.unpack(f"<{samples + 1}Q", data)
    times.sort()
    if not elapsed or not times[0] or times[-1] > elapsed:
        raise ValueError("invalid GPU timing record")
    return {
        "elapsed_ns": elapsed,
        "calls_per_second": samples * 1e9 / elapsed,
        "jitter_stddev_ns": statistics.pstdev(times),
        "latency_ns": {
            f"p{p}": times[math.ceil(p * samples / 100) - 1]
            for p in (50, 99, 99.9, 100)
        },
    }


def measure(
    *,
    mode: str = "unified",
    handler: str = "echo",
    samples: int = 10000,
    depth: int = 1,
) -> dict[str, object]:
    """Run one bounded experiment on the first visible device, with no CPU fallback."""
    if mode not in ("forward", "unified") or handler not in ("echo", "majority_vote"):
        raise ValueError("unsupported mode or handler")
    if mode == "forward" and handler != "echo":
        raise ValueError("forward bypasses handlers")
    if (
        type(depth) is not int
        or type(samples) is not int
        or not 1 <= depth <= min(256, samples)
        or samples > 1_000_000
    ):
        raise ValueError("require 1 <= depth <= 256 and depth <= samples <= 1000000")
    with TemporaryDirectory() as directory:
        executable = Path(directory) / "controller"
        source = Path(__file__).with_name("csrc") / "gpu_controller.cu"
        subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "-arch=native",
                "-O2",
                str(source),
                "-o",
                str(executable),
            ],
            check=True,
            timeout=120,
        )
        data = subprocess.check_output(
            [
                executable,
                str(depth),
                str(samples),
                str(function_id("echo")),
                str(function_id("majority_decode")),
                mode,
                handler,
            ],
            timeout=60,
        )
    return {
        "scope": "gpu_controller_emulation",
        "device": "cuda:0",
        "transport": "device_memory",
        "clock": "globaltimer",
        "hardware_feedback": False,
        "gpu_staging": False,
        "mode": mode,
        "handler": handler if mode == "unified" else None,
        "payload_bytes": 1,
        "warmup": 256,
        "samples": samples,
        "depth": depth,
        **_summarize(data, samples),
    }
