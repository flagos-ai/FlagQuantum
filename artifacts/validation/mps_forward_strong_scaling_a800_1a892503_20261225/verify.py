#!/usr/bin/env python3
"""Verify the current-head MPS pure-forward strong-scaling evidence.

This directory pins source revision 1a892503 and contains two kinds of
development evidence for that revision: the fixed-workload one-rank,
eight-rank, and sixteen-rank strong-scaling series, plus the fixed public
eighteen-case single-device FlagQuantum-versus-cuQuantum MPS comparison.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any


ROOT = Path(__file__).resolve().parent
SOURCE_REVISION = "1a892503bc99ad54a23288232cfd89a0df9066a0"
WORKLOAD_NAME = "tfim-64-d12-c64-s302"
TARGET_EFFICIENCY = {8: 0.70, 16: 0.60}
EXPECTED_HOSTS = {
    0: "bm-baai-dx-zone1-lc-a800-80g-15-171",
    1: "bm-baai-dx-zone1-lc-a800-80g-15-172",
}
CUQUANTUM_FILENAME = "mps-cuquantum-1a892503-172.json.gz"
CUQUANTUM_SCHEMA = "flagquantum.mps_cuquantum_forward.report.v1"
CUQUANTUM_VERSION = "26.12.0"
CUQUANTUM_CASES = 18
CUQUANTUM_GEOMEAN_SPEEDUP = 2.7172085143273277
CUQUANTUM_MINIMUM_SPEEDUP = 1.7514665493165271
CUQUANTUM_TARGET_SPEEDUP = 1.5
CUQUANTUM_QUALIFIED_COUNTS = {"gesvd": 18, "gesvdj": 17, "gesvdp": 0}
CUQUANTUM_FASTEST_COUNTS = {"gesvd": 18}
CUQUANTUM_CASE_NAMES = (
    "random-8-4-16-9308",
    "random-10-5-32-9310",
    "random-12-6-64-9312",
    "brickwork-8-8-16-9408",
    "brickwork-10-9-32-9410",
    "brickwork-12-10-64-9412",
    "qaoa-8-3-16-9508",
    "qaoa-10-4-32-9510",
    "qaoa-12-4-64-9512",
    "tfim-8-4-16-9608",
    "tfim-10-5-32-9610",
    "tfim-12-6-64-9612",
    "qft-8-1-16-9708",
    "qft-10-1-32-9710",
    "qft-12-1-64-9712",
    "swap-8-4-16-9808",
    "swap-10-4-32-9810",
    "swap-12-5-64-9812",
)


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


def check_cuquantum(payload: dict[str, Any]) -> dict[str, Any]:
    filename = CUQUANTUM_FILENAME
    require(
        payload.get("schema_version") == CUQUANTUM_SCHEMA,
        f"{filename}: unexpected schema",
    )
    require(
        payload.get("source_revision") == SOURCE_REVISION,
        f"{filename}: wrong source revision",
    )
    require(
        payload.get("world_size") == 1
        and payload.get("local_world_size") == 1
        and payload.get("node_count") == 1,
        f"{filename}: comparison is not a single-device run",
    )
    require(
        payload.get("distribution_semantics") == "single_device_fast_path",
        f"{filename}: unexpected distribution semantics",
    )
    require(
        payload.get("communication_bytes") == 0,
        f"{filename}: single-device run recorded communication",
    )
    require(
        payload.get("cuquantum_version") == CUQUANTUM_VERSION,
        f"{filename}: unexpected cuQuantum version",
    )
    require(payload.get("warmup") == 2, f"{filename}: wrong warmup count")
    require(payload.get("iterations") == 31, f"{filename}: wrong iteration count")
    summary = payload.get("summary")
    require(isinstance(summary, dict), f"{filename}: missing summary")
    for key, expected in (
        ("cases_total", CUQUANTUM_CASES),
        ("cases_accuracy_passed", CUQUANTUM_CASES),
    ):
        require(summary.get(key) == expected, f"{filename}: wrong {key}")
    for key in (
        "accuracy_passed",
        "timing_complete",
        "certified_set_complete",
        "single_node_target_met",
    ):
        require(summary.get(key) is True, f"{filename}: {key} is not true")
    for key in (
        "arbitrary_circuit_claim_allowed",
        "scalability_claim_allowed",
        "release_gate_allowed",
    ):
        require(summary.get(key) is False, f"{filename}: {key} must be false")
    require(
        payload.get("scalability_claim_allowed") is False,
        f"{filename}: top-level scalability claim must be false",
    )
    require(
        summary.get("single_node_target") == CUQUANTUM_TARGET_SPEEDUP,
        f"{filename}: target speedup changed",
    )
    results = payload.get("results")
    require(
        isinstance(results, list) and len(results) == CUQUANTUM_CASES,
        f"{filename}: wrong result count",
    )
    require(
        tuple(row.get("name") for row in results if isinstance(row, dict))
        == CUQUANTUM_CASE_NAMES,
        f"{filename}: case names or order changed",
    )
    ratios: list[float] = []
    qualified_counts = {driver: 0 for driver in CUQUANTUM_QUALIFIED_COUNTS}
    fastest_counts = {driver: 0 for driver in CUQUANTUM_FASTEST_COUNTS}
    for row in results:
        require(isinstance(row, dict), f"{filename}: invalid case row")
        require(
            row.get("accuracy_passed") is True,
            f"{filename}: case {row.get('name')} failed accuracy",
        )
        require(
            row.get("timing_complete") is True,
            f"{filename}: case {row.get('name')} is missing timing",
        )
        fastest = row.get("fastest_qualified_cuquantum")
        require(
            isinstance(fastest, str) and fastest in qualified_counts,
            f"{filename}: unknown fastest driver {fastest!r}",
        )
        require(
            fastest in row.get("qualified_cuquantum_drivers", []),
            f"{filename}: fastest driver did not qualify on {row.get('name')}",
        )
        fastest_counts[fastest] += 1
        for driver in qualified_counts:
            if driver in row.get("qualified_cuquantum_drivers", []):
                qualified_counts[driver] += 1
        samples = row.get("samples_ms")
        require(
            isinstance(samples, dict),
            f"{filename}: missing samples on {row.get('name')}",
        )
        for engine, values in samples.items():
            require(
                isinstance(values, list) and len(values) == 31,
                f"{filename}: incomplete {engine} samples on {row.get('name')}",
            )
            require(
                all(
                    type(value) in (int, float)
                    and math.isfinite(float(value))
                    and float(value) > 0.0
                    for value in values
                ),
                f"{filename}: invalid {engine} samples on {row.get('name')}",
            )
            recorded = row.get("median_ms", {}).get(engine)
            require(
                type(recorded) in (int, float)
                and close(statistics.median(values), float(recorded)),
                f"{filename}: recorded {engine} median does not match samples",
            )
        fastest_median = float(row["median_ms"][f"cuquantum.{fastest}"])
        flagquantum_median = float(row["median_ms"]["flagquantum"])
        ratio = row.get("speedup_vs_fastest_qualified_cuquantum")
        require(
            type(ratio) in (int, float)
            and math.isfinite(float(ratio))
            and close(float(ratio), fastest_median / flagquantum_median),
            f"{filename}: invalid speedup on {row.get('name')}",
        )
        ratios.append(float(ratio))
    require(
        qualified_counts == CUQUANTUM_QUALIFIED_COUNTS,
        f"{filename}: driver qualification counts changed",
    )
    require(
        fastest_counts == CUQUANTUM_FASTEST_COUNTS,
        f"{filename}: fastest driver counts changed",
    )
    geomean = statistics.geometric_mean(ratios)
    minimum = min(ratios)
    require(
        close(geomean, float(summary.get("cuquantum_geomean_speedup", 0.0))),
        f"{filename}: summary geomean does not match per-case speedups",
    )
    require(
        close(minimum, float(summary.get("cuquantum_minimum_speedup", 0.0))),
        f"{filename}: summary minimum does not match per-case speedups",
    )
    require(
        close(geomean, CUQUANTUM_GEOMEAN_SPEEDUP),
        f"{filename}: unexpected geomean speedup",
    )
    require(
        close(minimum, CUQUANTUM_MINIMUM_SPEEDUP),
        f"{filename}: unexpected minimum speedup",
    )
    require(
        geomean >= CUQUANTUM_TARGET_SPEEDUP,
        f"{filename}: target speedup not met",
    )
    return {
        "cuquantum_version": CUQUANTUM_VERSION,
        "source_revision": SOURCE_REVISION,
        "cases_total": CUQUANTUM_CASES,
        "cases_accuracy_passed": CUQUANTUM_CASES,
        "accuracy_passed": True,
        "timing_complete": True,
        "certified_set_complete": True,
        "cuquantum_geomean_speedup": geomean,
        "cuquantum_minimum_speedup": minimum,
        "target_geomean_speedup": CUQUANTUM_TARGET_SPEEDUP,
        "target_met": True,
        "fastest_driver_case_counts": fastest_counts,
        "qualified_driver_case_counts": qualified_counts,
        "claim_scope": str(summary.get("claim_scope")),
        "arbitrary_circuit_claim_allowed": False,
        "scalability_claim_allowed": False,
        "release_gate_allowed": False,
    }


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
    cuquantum_payload = load_payload(CUQUANTUM_FILENAME)
    cuquantum_result = check_cuquantum(cuquantum_payload)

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
        "source_revision": SOURCE_REVISION,
        "workload": WORKLOAD_NAME,
        "dtype": "torch.complex64",
        "distribution_semantics": "sharded_across_ranks",
        "scalability_claim_allowed": False,
        "release_gate_allowed": False,
        "world_size_results": [],
        "single_device_cuquantum": cuquantum_result,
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
            0.26262442860740703,
        ),
        "unexpected eight-rank efficiency",
    )
    require(
        close(
            summary["world_size_results"][2]["strong_scaling_efficiency"],
            0.07774007869907819,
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
