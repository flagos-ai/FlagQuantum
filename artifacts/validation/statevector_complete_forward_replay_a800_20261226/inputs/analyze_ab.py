#!/usr/bin/env python3
"""Validate and summarize the frozen final-candidate A/B collection."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

SCHEMA = "flagquantum-compactreplay-complex64-complete-forward-v1"
PROBE_SHA256 = "a84a1ae2abdf175a3217e5b374774117440610869019f5c449b9461407a5caaf"
PHASE_ARMS = (
    "baseline",
    "candidate",
    "candidate",
    "baseline",
    "baseline",
    "candidate",
)
CASES = {
    8: (
        "hea-24-8",
        "hea-28-8",
        "islands-24-8",
        "islands-28-8",
        "dense-24-8",
        "dense-28-8",
        "fanout-24-8",
        "fanout-28-8",
    ),
    16: (
        "hea-24-16",
        "hea-28-16",
        "islands-24-16",
        "islands-28-16",
        "dense-24-16",
        "dense-28-16",
        "fanout-24-16",
        "fanout-28-16",
    ),
}
EXPECTED_HASHES = {
    "baseline": {
        "chain_cut": "999d3db8fd119287a5eaa6e92d03e3d200972f1f9c19d81b1cce45d316e6b998",
        "product_graph": "7fe76cc8329712de7d33d8650cd3a78fd373d53b613a10dc6a52eb2d95e74592",
        "product": "bcdbbf0c1d6aef2c6745372e838ab82dc0ebbbb3cc0031cc6a5b85f8e25f65a6",
        "layers": "a05d19dd61ebb76e6541dbb104869a32dd40b6837cbe3bf670daf1fa821df98a",
        "forward_sweep": "00519ed9fe17f3746f504c4c246f82abcdb45705588229656ed496f3947bd4fc",
        "sweep_result": "f30d7b1b98e37858e5dcc700aee24d240e5df44ae4688edea3a64a67acf0cbe2",
        "layer_pair": "4119b184ba389b451724ba0f184ad0d9b399cc026c60c75413255a15a4a59b7f",
        "sharding_execution": "b45c7602c79554cc45296a033c102d5858d3bf3229e1d71060a67390fcc388e2",
        "pytorch": "a9529d08bbb1b4b6c9035892cbb8bfdeb9f1239845071659e600e74cb0e035bf",
    },
    "candidate": {
        "chain_cut": "999d3db8fd119287a5eaa6e92d03e3d200972f1f9c19d81b1cce45d316e6b998",
        "product_graph": "96a8dcc1d96b6361f36a2b861d3c2d5c5d16f3241cdd8af92eb22ccd35322fb9",
        "product": "2667e2739ad21e2cfceb59e143a850cc432aecca2804b2d12c6bf5a86509328e",
        "layers": "7acfcb70dc61f8b51c70fed4694a8bb5665d8581e5f2a33360980b01b3c57af2",
        "forward_sweep": "0ed046bcf2a0af885be6ec64173ff1c385edf8b1ca1e30fb01748467df9d4d12",
        "sweep_result": "afe47993844563c8e2438be5b0efd3ee587425f7d47c4cd332d6b6ab8bf5dd57",
        "layer_pair": "4119b184ba389b451724ba0f184ad0d9b399cc026c60c75413255a15a4a59b7f",
        "sharding_execution": "b45c7602c79554cc45296a033c102d5858d3bf3229e1d71060a67390fcc388e2",
        "pytorch": "37635ff298499c879414329cb8aae4d3cc7870a41b78617c9b90ca183999b7b8",
    },
}


def parse_records(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and item.get("schema") == SCHEMA:
            records.append(item)
    return records


def validate_record(
    record: dict[str, object], arm: str, world: int, case: str
) -> None:
    assert record["probe_sha256"] == PROBE_SHA256
    assert record["case"] == case
    assert record["dtype"] == "torch.complex64"
    assert record["world"] == world
    assert record["warmups"] == 8
    assert record["repetitions"] == 30
    assert record["correctness_passed"] is True
    assert record["reference_dtype"] == "torch.complex64"
    assert "A800" in str(record["device"])
    samples = record["iteration_elapsed_us"]
    assert isinstance(samples, list) and len(samples) == 30
    assert all(isinstance(value, (int, float)) and value > 0 for value in samples)
    planned = record["planned"]
    assert isinstance(planned, dict)
    assert planned["runtime_source_all_ranks_match"] is True
    sources = planned["runtime_sources"]
    assert isinstance(sources, dict)
    observed = {
        label: entry["sha256"] for label, entry in sources.items()
    }
    assert observed == EXPECTED_HASHES[arm], (
        f"{arm} {case} runtime source hash mismatch: {observed}"
    )
    dispatch = planned["writer_dispatch_trace"]
    assert dispatch["_write_short_pairs_calls_total"] == 0
    assert record["relative_l2"] < 1e-5
    assert record["max_abs"] < 1e-5
    assert abs(float(record["norm"]) - 1.0) < 1e-5


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def analyze(results: Path, world: int, output: Path, markdown: Path | None) -> None:
    cases = CASES[world]
    phase_records: list[dict[str, dict[str, object]]] = []
    phase_meta: list[dict[str, object]] = []
    environments: list[tuple[str, str, str, str]] = []
    for phase, arm in enumerate(PHASE_ARMS, 1):
        label = f"{phase:02d}_{arm}"
        ranks = (0, 1) if world == 16 else (0,)
        for rank in ranks:
            suffix = f".node{rank}" if world == 16 else ""
            exit_path = results / f"{label}.exit{suffix}"
            assert exit_path.read_text().strip() == "0", exit_path
            occupancy_suffix = f".node{rank}" if world == 16 else ""
            assert (
                results
                / f"{label}.pre.occupancy{occupancy_suffix}.csv"
            ).read_text().strip() == ""
            assert (
                results
                / f"{label}.post.occupancy{occupancy_suffix}.csv"
            ).read_text().strip() == ""
        log_path = results / (
            f"{label}.node0.log" if world == 16 else f"{label}.log"
        )
        records = parse_records(log_path)
        assert len(records) == len(cases), (label, len(records))
        by_case = {str(record["case"]): record for record in records}
        assert set(by_case) == set(cases)
        for case in cases:
            validate_record(by_case[case], arm, world, case)
            environments.append(
                (
                    str(by_case[case]["torch_version"]),
                    str(by_case[case]["cuda_version"]),
                    str(by_case[case]["device"]),
                    json.dumps(
                        by_case[case]["timing_protocol"],
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                )
            )
        phase_records.append(by_case)
        phase_meta.append(
            {
                "phase": phase,
                "arm": arm,
                "log": str(log_path.name),
                "case_medians_us": {
                    case: statistics.median(by_case[case]["iteration_elapsed_us"])
                    for case in cases
                },
            }
        )
    assert len(set(environments)) == 1
    assert (results / "COMPLETE").read_text().strip() == "complete"

    case_results: dict[str, dict[str, object]] = {}
    speedups: list[float] = []
    for case in cases:
        samples: dict[str, list[float]] = {"baseline": [], "candidate": []}
        phase_medians: dict[str, list[float]] = {
            "baseline": [],
            "candidate": [],
        }
        for phase, arm in enumerate(PHASE_ARMS):
            current = phase_records[phase][case]["iteration_elapsed_us"]
            samples[arm].extend(float(value) for value in current)
            phase_medians[arm].append(statistics.median(current))
        medians = {arm: statistics.median(values) for arm, values in samples.items()}
        speedup = medians["baseline"] / medians["candidate"]
        speedups.append(speedup)
        case_results[case] = {
            "baseline_samples": len(samples["baseline"]),
            "candidate_samples": len(samples["candidate"]),
            "baseline_median_us": medians["baseline"],
            "candidate_median_us": medians["candidate"],
            "candidate_speedup": speedup,
            "baseline_phase_medians_us": phase_medians["baseline"],
            "candidate_phase_medians_us": phase_medians["candidate"],
        }

    overall_geomean = geomean(speedups)
    min_case = min(case_results, key=lambda key: case_results[key]["candidate_speedup"])
    min_speedup = case_results[min_case]["candidate_speedup"]
    valid = overall_geomean > 1.0 and min_speedup >= 0.9523809523809523
    analysis = {
        "valid": valid,
        "world": world,
        "protocol": {
            "phase_arms": list(PHASE_ARMS),
            "warmups_per_phase": 8,
            "repetitions_per_phase": 30,
            "samples_per_arm": 90,
            "aggregation": "pooled iteration maximum-rank median",
        },
        "sources": {
            "baseline": "78d3b76ec489f71717093be1b92f433bbcb23c19",
            "candidate": "9dbba4a1620d8409a1056714ffc4ef566f0e8741",
        },
        "geomean_candidate_speedup": overall_geomean,
        "minimum_case": min_case,
        "minimum_speedup": min_speedup,
        "cases": case_results,
        "phase_metadata": phase_meta,
        "correctness": {
            "maximum_relative_l2": max(
                float(record["relative_l2"])
                for phase in phase_records
                for record in phase.values()
            ),
            "maximum_absolute": max(
                float(record["max_abs"])
                for phase in phase_records
                for record in phase.values()
            ),
        },
    }
    output.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    if markdown is not None:
        lines = [
            f"# Final candidate A/B world {world}",
            "",
            f"Valid: `{str(valid).lower()}`",
            "",
            f"Geometric-mean candidate speedup: `{overall_geomean:.4f}x`",
            "",
            f"Minimum case speedup: `{min_speedup:.4f}x` ({min_case})",
            "",
            "| Case | Main median (us) | Candidate median (us) | Speedup |",
            "| --- | ---: | ---: | ---: |",
        ]
        for case in cases:
            row = case_results[case]
            lines.append(
                f"| `{case}` | {row['baseline_median_us']:.4f} | "
                f"{row['candidate_median_us']:.4f} | "
                f"{row['candidate_speedup']:.4f}x |"
            )
        lines.append("")
        markdown.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--world", type=int, choices=(8, 16), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    analyze(args.results_dir, args.world, args.output, args.markdown)


if __name__ == "__main__":
    main()
