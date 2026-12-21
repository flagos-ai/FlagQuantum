"""Send a verified batch between two provisioned GPU peers."""

import argparse
import csv
import json
import os
import shlex
from pathlib import Path

from flagquantum.compute import realtime as rt
from flagquantum.compute.fqlink import Controller, GpuEndpoint, GpuSender


def endpoint(role: str) -> GpuEndpoint:
    host, path, device, gpu, gid = shlex.split(os.environ["FQLINK_RDMA_" + role])
    return GpuEndpoint(path, device, int(gpu), int(gid), host)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rpc", action="store_true", help="request GPU majority replies"
    )
    parser.add_argument("--qp-type", choices=("rc", "uc"), default="rc")
    parser.add_argument("--count", type=int)
    parser.add_argument("--tx-csv", type=Path, help="write a new GPU submission log")
    args = parser.parse_args()
    if args.rpc and args.qp_type == "uc":
        parser.error("RPC requires RC")
    limit = 256 if args.qp_type == "uc" else 65536
    if args.count is None:
        args.count = min(limit, 1024)
    if not 1 <= args.count <= limit:
        parser.error(f"count must be 1 through {limit}")
    if not all(os.getenv("FQLINK_RDMA_" + role) for role in ("CLIENT", "SERVER")):
        parser.error("set FQLINK_RDMA_CLIENT and FQLINK_RDMA_SERVER first")
    function = rt.function_id("majority_decode" if args.rpc else "echo")
    frames = [
        rt.frame_request(
            rt.RPCHeader(function, 1, seq), bytes([seq % 32]), slot_size=64
        )
        for seq in range(args.count)
    ]
    client, peer = endpoint("CLIENT"), endpoint("SERVER")
    if client.host == peer.host:
        parser.error("use two distinct hosts for this example")
    with GpuSender(client, peer, rpc=args.rpc, qp_type=args.qp_type) as sender:
        if args.rpc:
            replies = Controller(sender).replay(frames)
            expected = [
                bytes([int((i % 32).bit_count() >= 3)]) for i in range(args.count)
            ]
            if replies != expected:
                raise RuntimeError("unexpected GPU majority result")
        else:
            sender.send_slots(frames)
        if args.tx_csv:
            with args.tx_csv.open("x", encoding="utf-8", newline="") as log:
                writer = csv.writer(log)
                writer.writerow(("seq", "gpu_submit_ns"))
                writer.writerows(
                    (i, row.start_ns) for i, row in enumerate(sender.samples)
                )
        print(
            json.dumps(
                {
                    "peer": "gpu",
                    "hardware_feedback": False,
                    "world_size": 2,
                    "node_count": 2,
                    "local_world_size": 1,
                    "rank_ownership": {
                        "0": "sender",
                        "1": "responder" if args.rpc else "receiver",
                    },
                    "memory": "GPU slots and mapped host queues",
                    "communication": f"RoCEv2 {sender.qp_type.upper()} SEND/RECV",
                    "distribution_semantics": "point_to_point",
                    "scalability_claim_allowed": False,
                    "blockers": ["single outstanding message", "no physical FPGA"],
                    **sender.statistics(),
                }
            )
        )


if __name__ == "__main__":
    main()
