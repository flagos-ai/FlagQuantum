#!/usr/bin/env python3
"""Verify the recorded MPS pure-forward strong-scaling evidence."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parent
WORKLOAD_NAME = "tfim-64-d12-c64-s302"
TARGET_EFFICIENCY = {8: 0.70, 16: 0.60}
EXPECTED_HOSTS = {
    0: "bm-baai-dx-zone1-lc-a800-80g-15-171",
    1: "bm-baai-dx-zone1-lc-a800-80g-15-172",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close(actual: float, expected: float, *, tolerance: float = 1e-12) -> bool:
    return abs(actual - expected) <= tolerance * max(1.0, abs(expected))


def load_payload(filename: str) -> dict[str, Any]:
    with gzip.open(ROOT / filename, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    require(isinstance(payload, dict), f"{filename}: top-level value must be an object")
    return payload


def check_common(payload: dict[str, Any], *, world_size: int, filename: str) -> None:
    expected_node_count = 2 if world_size == 16 else 1
    expected_local_world = 8 if world_size >= 8 else 1
    require(payload["world_size"] == world_size, f"{filename}: wrong world size")
    require(
        payload["local_world_size"] == expected_local_world,
        f"{filename}: wrong local world size",
    )
    require(payload["node_count"] == expected_node_count, f"{filename}: wrong node count")
    require(
        payload["distribution_semantics"] == "sharded_across_ranks",
        f"{filename}: workload is not sharded",
    )
    require(payload["validation_blockers"] == [], f"{filename}: validation blockers remain")
    require(
        payload["scalability_claim_allowed"] is False,
        f"{filename}: development evidence must not allow a scalability claim",
    )
    require(
        payload["release_gate_allowed"] is False,
        f"{filename}: development evidence must not pass the release gate",
    )
    require(
        "unsigned_development_run_not_release_evidence" in payload["scalability_blockers"],
        f"{filename}: missing unsigned-run blocker",
    )
    require(
        payload["workload"]["name"] == WORKLOAD_NAME,
        f"{filename}: unexpected primary workload",
    )
    require(
        payload["workload"]["dtype"] == "torch.complex64",
        f"{filename}: wrong workload dtype",
    )
    require(payload["timing"]["sample_count"] == 11, f"{filename}: wrong sample count")
    require(payload["timing"]["warmup"] == 2, f"{filename}: wrong warmup count")
    require(
        len(payload["timing"]["rank_host_median_seconds"]) == world_size,
        f"{filename}: rank timing count does not match world size",
    )

    placements = payload["rank_placement"]
    require(len(placements) == world_size, f"{filename}: incomplete rank placement")
    for expected_rank, placement in enumerate(placements):
        node_rank = expected_rank // expected_local_world
        local_rank = expected_rank % expected_local_world
        require(placement["rank"] == expected_rank, f"{filename}: rank placement gap")
        require(
            placement["node_rank"] == node_rank,
            f"{filename}: wrong node assignment for rank {expected_rank}",
        )
        require(
            placement["local_rank"] == local_rank,
            f"{filename}: wrong local rank for rank {expected_rank}",
        )
        require(
            placement["hostname"] == EXPECTED_HOSTS[node_rank],
            f"{filename}: wrong host for rank {expected_rank}",
        )

    wires_per_rank = 64 // world_size
    expected_ownership = [
        list(range(rank * wires_per_rank, (rank + 1) * wires_per_rank))
        for rank in range(world_size)
    ]
    require(
        payload["ownership_by_rank"] == expected_ownership,
        f"{filename}: rank ownership is not contiguous and complete",
    )
    require(
        len(payload["rank_records"]) == world_size,
        f"{filename}: missing rank records",
    )


def check_result(payload: dict[str, Any], *, world_size: int, filename: str) -> None:
    check_common(payload, world_size=world_size, filename=filename)
    correctness = payload["correctness"]
    require(correctness["passed"] is True, f"{filename}: correctness failed")
    require(correctness["failed_cases"] == [], f"{filename}: failed precision cases")

    skipped = payload["skipped_precision_cases"]
    if world_size == 16:
        require(
            correctness["passed_case_count"] == 3,
            f"{filename}: expected three eligible precision cases",
        )
        require(len(skipped) == 3, f"{filename}: expected three skipped precision cases")
        require(
            sorted(case["name"] for case in skipped)
            == sorted(
                [
                    "ghz-8-d1-c2-s802",
                    "brickwork-8-d8-c16-s808",
                    "brickwork-12-d8-c64-s1212",
                ]
            ),
            f"{filename}: unexpected skipped cases",
        )
        require(
            all(
                case["reason"] == "world_size_exceeds_rank_owned_sites"
                for case in skipped
            ),
            f"{filename}: skipped cases have an unexpected reason",
        )
    else:
        require(
            correctness["passed_case_count"] == 6,
            f"{filename}: expected six passing precision cases",
        )
        require(skipped == [], f"{filename}: unexpected skipped precision case")

    partitioned = payload["communication"]["partitioned_by_rank"]
    require(len(partitioned) == world_size, f"{filename}: incomplete communication ledger")
    require(
        [entry["rank"] for entry in partitioned] == list(range(world_size)),
        f"{filename}: communication ledger rank order is invalid",
    )
    cuda_ipc_bytes = sum(entry["cuda_ipc_bytes"] for entry in partitioned)
    fallback_bytes = sum(entry["fallback_bytes"] for entry in partitioned)
    transport_stats = [
        record.get("last_iteration_transport_stats") or {}
        for record in payload["rank_records"]
    ]
    cuda_ipc_sent = sum(entry.get("cuda_ipc_bytes_sent", 0) for entry in transport_stats)
    cuda_ipc_received = sum(
        entry.get("cuda_ipc_bytes_received", 0) for entry in transport_stats
    )
    fallback_sent = sum(entry.get("fallback_bytes_sent", 0) for entry in transport_stats)
    fallback_received = sum(
        entry.get("fallback_bytes_received", 0) for entry in transport_stats
    )

    if world_size in (1, 8):
        require(fallback_bytes == 0, f"{filename}: unexpected fallback bytes")
        require(fallback_sent == fallback_received == 0, f"{filename}: unexpected fallback")
        require(
            all(entry["fallback_messages"] == 0 for entry in partitioned),
            f"{filename}: unexpected fallback messages",
        )
    else:
        expected_fallback_total = 2_512_192
        require(
            fallback_bytes == expected_fallback_total,
            f"{filename}: wrong cross-host fallback ledger",
        )
        require(
            fallback_sent == fallback_received == 1_256_096,
            f"{filename}: asymmetric cross-host fallback total",
        )
        fallback_ranks = [
            entry["rank"] for entry in partitioned if entry["fallback_messages"] != 0
        ]
        require(fallback_ranks == [7, 8], f"{filename}: fallback crosses other links")
        require(
            payload["transport_mode"]
            == "cuda-ipc"
            and payload["communication_scope"]
            == "same_host_cuda_ipc_with_cross_host_torch_distributed_nccl_fallback",
            f"{filename}: ambiguous transport declaration",
        )
        for index, expected in ((7, (657_536, 598_560)), (8, (598_560, 657_536))):
            stats = transport_stats[index]
            require(
                (
                    stats.get("fallback_bytes_sent"),
                    stats.get("fallback_bytes_received"),
                )
                == expected,
                f"{filename}: wrong fallback direction on rank {index}",
            )

    require(
        cuda_ipc_sent == cuda_ipc_received,
        f"{filename}: CUDA IPC send and receive totals differ",
    )
    if world_size >= 8:
        require(
            cuda_ipc_bytes == cuda_ipc_sent + cuda_ipc_received,
            f"{filename}: CUDA IPC ledger mismatch",
        )
    require(
        "weak_scaling_world_64_not_measured_by_runner"
        in payload["scalability_blockers"],
        f"{filename}: missing 64-rank blocker",
    )


def main() -> int:
    payloads = {
        1: load_payload("w1-171.json.gz"),
        8: load_payload("w8-171.json.gz"),
        16: load_payload("w16-171-172.json.gz"),
    }
    filenames = {
        1: "w1-171.json.gz",
        8: "w8-171.json.gz",
        16: "w16-171-172.json.gz",
    }
    for world_size, payload in payloads.items():
        check_result(
            payload,
            world_size=world_size,
            filename=filenames[world_size],
        )

    reference_digest = payloads[1]["gate_digests_sha256"]
    for world_size in (8, 16):
        require(
            payloads[world_size]["gate_digests_sha256"] == reference_digest,
            f"{filenames[world_size]}: gate digests changed across world sizes",
        )
        require(
            payloads[world_size]["workload"] == payloads[1]["workload"],
            f"{filenames[world_size]}: primary workload changed across world sizes",
        )

    baseline_seconds = payloads[1]["timing"]["median_seconds"]
    summary: dict[str, Any] = {
        "schema_version": 1,
        "workload": WORKLOAD_NAME,
        "dtype": "torch.complex64",
        "distribution_semantics": "sharded_across_ranks",
        "scalability_claim_allowed": False,
        "release_gate_allowed": False,
        "world_size_results": [],
    }
    for world_size in (1, 8, 16):
        payload = payloads[world_size]
        median_seconds = payload["timing"]["median_seconds"]
        speedup = baseline_seconds / median_seconds
        efficiency = baseline_seconds / (world_size * median_seconds)
        target = TARGET_EFFICIENCY.get(world_size)
        result = {
            "world_size": world_size,
            "local_world_size": payload["local_world_size"],
            "node_count": payload["node_count"],
            "median_seconds": median_seconds,
            "speedup_over_world_1": speedup,
            "strong_scaling_efficiency": efficiency,
            "target_efficiency": target,
            "target_met": None if target is None else efficiency >= target,
            "passed_precision_case_count": payload["correctness"]["passed_case_count"],
            "skipped_precision_case_count": len(payload["skipped_precision_cases"]),
            "communication_bytes_sum": sum(
                entry["communication_bytes"]
                for entry in payload["communication"]["partitioned_by_rank"]
            ),
            "maximum_rank_communication_bytes": payload["communication"][
                "maximum_rank_communication_bytes"
            ],
            "cuda_ipc_bytes_sum": sum(
                entry["cuda_ipc_bytes"]
                for entry in payload["communication"]["partitioned_by_rank"]
            ),
            "fallback_bytes_sum": sum(
                entry["fallback_bytes"]
                for entry in payload["communication"]["partitioned_by_rank"]
            ),
        }
        summary["world_size_results"].append(result)

    require(
        close(
            summary["world_size_results"][1]["strong_scaling_efficiency"],
            0.2844847126802717,
        ),
        "unexpected eight-rank efficiency",
    )
    require(
        close(
            summary["world_size_results"][2]["strong_scaling_efficiency"],
            0.09017473365002203,
        ),
        "unexpected sixteen-rank efficiency",
    )
    require(summary["world_size_results"][1]["target_met"] is False, "eight-rank target unexpectedly passed")
    require(summary["world_size_results"][2]["target_met"] is False, "sixteen-rank target unexpectedly passed")

    json.dump(summary, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
