#!/usr/bin/env python3
"""Verify the deferred-NCCL 16-rank A/B development evidence."""

from __future__ import annotations

import gzip
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SOURCE_REVISION = "48aff6fe0b28856498887eae7637a9821bb6233a"
SCHEMA = "flagquantum.mps_forward_strong_scaling.artifact.v1"
WORKLOAD = {
    "cap": 64,
    "cutoff": 0.0,
    "depth": 12,
    "dtype": "torch.complex64",
    "family": "tfim",
    "gate_count": 1524,
    "gate_digest_sha256": "0f2434fb9a869d87e1a8440da15d72395941b4588321fb5b6ce0f71385f161a3",
    "name": "tfim-64-d12-c64-s302",
    "rebalance_threshold": None,
    "role": "primary",
    "seed": 302,
    "wires": 64,
}
HOSTS = {
    0: "bm-baai-dx-zone1-lc-a800-80g-15-171",
    1: "bm-baai-dx-zone1-lc-a800-80g-15-172",
}
FILES = {
    "w1": "w1-48aff6fe-171.json.gz",
    "w8": "w8-deferred-48aff6fe-171.json.gz",
    "a1": "a1-48aff6fe-171.json.gz",
    "a2": "a2-48aff6fe-171.json.gz",
    "b1": "b1-48aff6fe-171.json.gz",
    "b2": "b2-48aff6fe-171.json.gz",
}
CONFIGS = {
    "w1": (1, 1, "cuda-ipc-deferred-nccl"),
    "w8": (8, 1, "cuda-ipc-deferred-nccl"),
    "a1": (16, 2, "cuda-ipc"),
    "a2": (16, 2, "cuda-ipc"),
    "b1": (16, 2, "cuda-ipc-deferred-nccl"),
    "b2": (16, 2, "cuda-ipc-deferred-nccl"),
}
SCOPES = {
    "cuda-ipc": "same_host_cuda_ipc_with_cross_host_torch_distributed_nccl_fallback",
    "cuda-ipc-deferred-nccl": "same_host_cuda_ipc_with_cross_host_deferred_nccl_fallback",
}
SKIPPED_NAMES = [
    "ghz-8-d1-c2-s802",
    "brickwork-8-d8-c16-s808",
    "brickwork-12-d8-c64-s1212",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close(actual: float, expected: float, *, tolerance: float = 1e-12) -> bool:
    return abs(actual - expected) <= tolerance * max(1.0, abs(expected))


def load_payload(key: str) -> dict[str, Any]:
    with gzip.open(ROOT / FILES[key], "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    require(isinstance(payload, dict), f"{key}: payload is not an object")
    return payload


def check_samples(values: Any, recorded: float, label: str) -> None:
    require(isinstance(values, list) and len(values) == 11, f"{label}: wrong samples")
    require(
        all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values),
        f"{label}: invalid samples",
    )
    require(close(statistics.median(values), recorded), f"{label}: median mismatch")


def check_common(payload: dict[str, Any], key: str) -> None:
    world, nodes, mode = CONFIGS[key]
    label = FILES[key]
    require(payload["schema_version"] == SCHEMA, f"{label}: schema")
    require(
        payload["artifact_class"] == "measured_development_run",
        f"{label}: artifact class",
    )
    require(
        payload["distribution_semantics"] == "sharded_across_ranks",
        f"{label}: sharding",
    )
    require(
        (payload["world_size"], payload["node_count"]) == (world, nodes),
        f"{label}: topology",
    )
    require(
        payload["local_world_size"] == (8 if world > 1 else 1), f"{label}: local world"
    )
    require(payload["validation_blockers"] == [], f"{label}: validation blockers")
    require(
        payload["scalability_claim_allowed"] is False, f"{label}: scalability claim"
    )
    require(payload["release_gate_allowed"] is False, f"{label}: release gate")
    require(payload["non_release_evidence"] is True, f"{label}: evidence class")
    require(payload["workload"] == WORKLOAD, f"{label}: workload")
    timing = payload["timing"]
    require(
        (timing["warmup"], timing["iterations"], timing["sample_count"]) == (2, 11, 11),
        f"{label}: timing protocol",
    )
    check_samples(timing["samples_seconds"], timing["median_seconds"], f"{label}: host")
    check_samples(
        timing["device_samples_seconds"],
        timing["device_median_seconds"],
        f"{label}: device",
    )
    require(
        len(timing["rank_host_median_seconds"]) == world, f"{label}: rank host timings"
    )

    placements = payload["rank_placement"]
    require(len(placements) == world, f"{label}: placement count")
    for rank, placement in enumerate(placements):
        local = 8 if world > 1 else 1
        require(
            (
                placement["rank"],
                placement["node_rank"],
                placement["local_rank"],
                placement["hostname"],
            )
            == (rank, rank // local, rank % local, HOSTS[rank // local]),
            f"{label}: rank {rank} placement",
        )

    width = 64 // world
    expected_ownership = [list(range(r * width, (r + 1) * width)) for r in range(world)]
    require(payload["ownership_by_rank"] == expected_ownership, f"{label}: ownership")

    reachable = payload["scalability_blockers"]
    expected = {
        "unsigned_development_run_not_release_evidence",
        "single_artifact_does_not_certify_cross_world_strong_scaling",
        "single_card_cuquantum_comparison_not_performed_by_runner",
        "weak_scaling_world_64_not_measured_by_runner",
    }
    require(expected.issubset(reachable), f"{label}: missing common blockers")
    if mode == "cuda-ipc-deferred-nccl":
        require(
            "deferred_nccl_transport_is_experimental_opt_in" in reachable,
            f"{label}: experimental opt-in blocker",
        )
    else:
        require(
            "deferred_nccl_transport_is_experimental_opt_in" not in reachable,
            f"{label}: unexpected experimental blocker",
        )
    require(payload["transport_mode"] == mode, f"{label}: transport mode")
    require(
        payload["communication_scope"] == SCOPES[mode], f"{label}: communication scope"
    )
    require(payload["automatic_transport_drain"] is True, f"{label}: automatic drain")


def check_correctness(payload: dict[str, Any], key: str) -> None:
    world = CONFIGS[key][0]
    label = FILES[key]
    correctness = payload["correctness"]
    require(
        correctness["passed"] is True and correctness["failed_cases"] == [],
        f"{label}: correctness",
    )
    expected_count = 3 if world == 16 else 6
    require(
        correctness["passed_case_count"] == expected_count
        and len(correctness["passed_cases"]) == expected_count,
        f"{label}: passed count",
    )
    for case in correctness["cases"]:
        comparison = case["comparison"]
        require(
            case["passed"] is True
            and case["error"] is None
            and case["reference"]["independent"] is True,
            f"{label}: case metadata",
        )
        require(
            comparison["all_values_finite"] is True and comparison["passed"] is True,
            f"{label}: numerical gate",
        )
        require(
            comparison["fidelity_error"] <= case["tolerances"]["fidelity_error"],
            f"{label}: fidelity tolerance",
        )
        require(
            comparison["norm_squared_relative_error"]
            <= case["tolerances"]["norm_squared_relative_error"],
            f"{label}: norm tolerance",
        )
    skipped = payload["skipped_precision_cases"]
    if world == 16:
        require(
            [case["name"] for case in skipped] == SKIPPED_NAMES,
            f"{label}: skipped names",
        )
        require(
            all(
                case["reason"] == "world_size_exceeds_rank_owned_sites"
                for case in skipped
            ),
            f"{label}: skipped reason",
        )
    else:
        require(skipped == [], f"{label}: unexpected skips")


def check_communication(payload: dict[str, Any], key: str) -> dict[str, Any]:
    world, _, mode = CONFIGS[key]
    label = FILES[key]
    partition = payload["communication"]["partitioned_by_rank"]
    require(
        len(partition) == world
        and [x["rank"] for x in partition] == list(range(world)),
        f"{label}: communication ledger",
    )
    require(
        all(x["transport_mode"] == mode for x in partition),
        f"{label}: partition transport",
    )
    totals = {
        name: sum(x[name] for x in partition)
        for name in (
            "communication_bytes",
            "cuda_ipc_bytes",
            "fallback_bytes",
            "fallback_messages",
        )
    }
    stats = [
        record.get("last_iteration_transport_stats") or {}
        for record in payload["rank_records"]
    ]
    ipc_sent = sum(x.get("cuda_ipc_bytes_sent", 0) for x in stats)
    ipc_received = sum(x.get("cuda_ipc_bytes_received", 0) for x in stats)
    fallback_sent = sum(x.get("fallback_bytes_sent", 0) for x in stats)
    fallback_received = sum(x.get("fallback_bytes_received", 0) for x in stats)
    maximum = payload["communication"]["maximum_rank_communication_bytes"]

    if world == 1:
        require(
            totals["communication_bytes"] == 40 and maximum == 40,
            f"{label}: single-rank traffic",
        )
        require(
            totals["cuda_ipc_bytes"]
            == totals["fallback_bytes"]
            == totals["fallback_messages"]
            == 0,
            f"{label}: single-rank transport",
        )
        entry = partition[0]
        require(
            (
                entry["canonicalization_bytes"],
                entry["canonicalization_messages"],
                entry["transport_p2p_bytes"],
                entry["transport_p2p_messages"],
            )
            == (40, 3, 0, 0),
            f"{label}: canonicalization",
        )
        require(stats == [{}], f"{label}: unexpected single-rank transport stats")
    elif world == 16:
        require(totals["communication_bytes"] == 33_087_808, f"{label}: total traffic")
        require(totals["cuda_ipc_bytes"] == 30_574_976, f"{label}: IPC traffic")
        require(totals["fallback_bytes"] == 2_512_192, f"{label}: fallback traffic")
        require(
            (ipc_sent, ipc_received) == (15_287_488, 15_287_488),
            f"{label}: IPC directions",
        )
        require(
            (fallback_sent, fallback_received) == (1_256_096, 1_256_096),
            f"{label}: fallback directions",
        )
        require(
            [x["rank"] for x in partition if x["fallback_bytes"]] == [7, 8],
            f"{label}: fallback ranks",
        )
        expected = {
            7: (657_536, 598_560, 13, 12),
            8: (598_560, 657_536, 12, 13),
        }
        for rank, values in expected.items():
            current = stats[rank]
            actual = (
                current["fallback_bytes_sent"],
                current["fallback_bytes_received"],
                current["fallback_messages_sent"],
                current["fallback_messages_received"],
            )
            require(actual == values, f"{label}: rank {rank} fallback direction")
    elif world == 8:
        require(totals["communication_bytes"] == 17_585_664, f"{label}: total traffic")
        require(totals["cuda_ipc_bytes"] == 17_585_344, f"{label}: IPC traffic")
        require(
            totals["fallback_bytes"] == totals["fallback_messages"] == 0,
            f"{label}: fallback traffic",
        )
        require(
            (ipc_sent, ipc_received) == (8_792_672, 8_792_672),
            f"{label}: IPC directions",
        )
        require(
            (fallback_sent, fallback_received) == (0, 0),
            f"{label}: fallback directions",
        )
    else:
        require(world == 8, f"{label}: unexpected world")

    if world >= 8:
        require(maximum == 2_512_232, f"{label}: maximum rank traffic")
        require(
            totals["cuda_ipc_bytes"] == ipc_sent + ipc_received,
            f"{label}: IPC accounting",
        )
        require(
            totals["fallback_bytes"] == fallback_sent + fallback_received,
            f"{label}: fallback accounting",
        )
        for rank, (entry, current) in enumerate(zip(partition, stats, strict=True)):
            require(
                entry["cuda_ipc_bytes"]
                == current.get("cuda_ipc_bytes_sent", 0)
                + current.get("cuda_ipc_bytes_received", 0),
                f"{label}: rank {rank} IPC ledger",
            )
            require(
                entry["cuda_ipc_messages"]
                == current.get("cuda_ipc_messages_sent", 0)
                + current.get("cuda_ipc_messages_received", 0),
                f"{label}: rank {rank} IPC messages",
            )
            require(
                entry["fallback_bytes"]
                == current.get("fallback_bytes_sent", 0)
                + current.get("fallback_bytes_received", 0),
                f"{label}: rank {rank} fallback ledger",
            )
            require(
                entry["fallback_messages"]
                == current.get("fallback_messages_sent", 0)
                + current.get("fallback_messages_received", 0),
                f"{label}: rank {rank} fallback messages",
            )
            require(
                entry["transport_drain_count"] == current.get("drain_count"),
                f"{label}: rank {rank} drain",
            )

    return {
        "communication_bytes": totals["communication_bytes"],
        "cuda_ipc_bytes": totals["cuda_ipc_bytes"],
        "fallback_bytes": totals["fallback_bytes"],
        "fallback_messages": totals["fallback_messages"],
        "maximum_rank_communication_bytes": maximum,
    }


def leg(payload: dict[str, Any]) -> dict[str, float]:
    timing = payload["timing"]
    return {
        "median_seconds": float(timing["median_seconds"]),
        "device_median_seconds": float(timing["device_median_seconds"]),
        "mean_seconds": float(timing["mean_seconds"]),
    }


def main() -> int:
    payloads = {key: load_payload(key) for key in FILES}
    for key, payload in payloads.items():
        check_common(payload, key)
        check_correctness(payload, key)
    communication = {
        key: check_communication(payload, key) for key, payload in payloads.items()
    }
    for key in ("w8", "a1", "a2", "b1", "b2"):
        require(
            payloads[key]["workload"] == payloads["w1"]["workload"],
            f"{key}: workload drift",
        )
        require(
            payloads[key]["gate_digests_sha256"]
            == payloads["w1"]["gate_digests_sha256"],
            f"{key}: digest drift",
        )
    for key in ("a2", "b1", "b2"):
        require(
            payloads[key]["correctness"] == payloads["a1"]["correctness"],
            f"{key}: A/B accuracy drift",
        )

    baseline = leg(payloads["w1"])["median_seconds"]
    legs = {key: leg(payload) for key, payload in payloads.items()}
    w8_speedup = baseline / legs["w8"]["median_seconds"]
    w8_efficiency = w8_speedup / 8
    paired = {}
    for index in (1, 2):
        a, b = legs[f"a{index}"]["median_seconds"], legs[f"b{index}"]["median_seconds"]
        paired[str(index)] = {
            "speedup": a / b,
            "cuda_ipc_efficiency": baseline / (16 * a),
            "deferred_nccl_efficiency": baseline / (16 * b),
        }
    a_mean = statistics.mean(legs[key]["median_seconds"] for key in ("a1", "a2"))
    b_mean = statistics.mean(legs[key]["median_seconds"] for key in ("b1", "b2"))
    a_eff, b_eff = baseline / (16 * a_mean), baseline / (16 * b_mean)
    summary = {
        "schema_version": 1,
        "source_revision": SOURCE_REVISION,
        "workload": WORKLOAD["name"],
        "dtype": WORKLOAD["dtype"],
        "ab_order": ["a1", "b1", "b2", "a2"],
        "scalability_claim_allowed": False,
        "release_gate_allowed": False,
        "legs": legs,
        "communication": communication,
        "w8": {
            "speedup_over_w1": w8_speedup,
            "efficiency": w8_efficiency,
            "target": 0.70,
            "target_met": w8_efficiency >= 0.70,
        },
        "ab16": {
            "a_mean_median_seconds": a_mean,
            "b_mean_median_seconds": b_mean,
            "a_mean_device_median_seconds": statistics.mean(
                legs[key]["device_median_seconds"] for key in ("a1", "a2")
            ),
            "b_mean_device_median_seconds": statistics.mean(
                legs[key]["device_median_seconds"] for key in ("b1", "b2")
            ),
            "a_mean_mean_seconds": statistics.mean(
                legs[key]["mean_seconds"] for key in ("a1", "a2")
            ),
            "b_mean_mean_seconds": statistics.mean(
                legs[key]["mean_seconds"] for key in ("b1", "b2")
            ),
            "paired": paired,
            "overall_speedup": a_mean / b_mean,
            "cuda_ipc_efficiency": a_eff,
            "deferred_nccl_efficiency": b_eff,
            "target_efficiency": 0.60,
            "cuda_ipc_target_met": a_eff >= 0.60,
            "deferred_nccl_target_met": b_eff >= 0.60,
        },
        "unmeasured": ["weak_scaling_world_64"],
    }
    require(close(w8_efficiency, 0.24183391549179126), "w8 efficiency drift")
    require(
        close(a_mean, 0.3100344268605113) and close(b_mean, 0.2306088339537382),
        "A/B mean drift",
    )
    require(
        close(summary["ab16"]["overall_speedup"], 1.344416957256314),
        "A/B speedup drift",
    )
    require(close(paired["1"]["speedup"], 1.3377238534560776), "A/B pair 1 drift")
    require(close(paired["2"]["speedup"], 1.3513339619589368), "A/B pair 2 drift")
    require(
        close(a_eff, 0.07789044246250501) and close(b_eff, 0.104717231654789),
        "A/B efficiency drift",
    )
    require(summary["w8"]["target_met"] is False, "w8 target unexpectedly met")
    require(
        summary["ab16"]["cuda_ipc_target_met"] is False, "A target unexpectedly met"
    )
    require(
        summary["ab16"]["deferred_nccl_target_met"] is False,
        "B target unexpectedly met",
    )
    json.dump(summary, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
