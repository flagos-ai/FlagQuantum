"""Measure simulated controller RPC round trips including process notifications."""

import argparse
import json
import math
from time import perf_counter_ns

from flagquantum.compute.local.fqlink import Controller, Server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    server = Server(device=args.device)
    server.register("echo", "echo")
    payload = b"hello"
    warmup = 32
    durations = []
    with server:
        controller = Controller(server)
        for i in range(warmup + args.samples):
            before = perf_counter_ns()
            reply = controller.call("echo", payload, request_id=i)
            elapsed = perf_counter_ns() - before
            if reply != payload:
                raise RuntimeError("echo mismatch")
            if i >= warmup:
                durations.append(elapsed)
    durations.sort()
    print(
        json.dumps(
            {
                "scope": "simulated_controller_round_trip",
                "device": args.device,
                "transport": "shared_memory",
                "gpu_staging": args.device == "cuda",
                "hardware_feedback": False,
                "samples": args.samples,
                "warmup": warmup,
                "payload_bytes": len(payload),
                "latency_ns": {
                    f"p{p}": durations[math.ceil(p * len(durations) / 100) - 1]
                    for p in (50, 99, 99.9, 100)
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
