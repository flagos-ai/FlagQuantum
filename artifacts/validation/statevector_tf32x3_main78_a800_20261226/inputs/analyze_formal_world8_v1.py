# Analyze the frozen six-phase world-8 A800 result set.
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


CASES = (
    "hea-24-8",
    "hea-28-8",
    "islands-24-8",
    "islands-28-8",
    "dense-24-8",
    "dense-28-8",
    "fanout-24-8",
    "fanout-28-8",
)
PHASES = (
    ("baseline", "A1"),
    ("candidate", "B1"),
    ("candidate", "B2"),
    ("baseline", "A2"),
    ("baseline", "A3"),
    ("candidate", "B3"),
)
SCHEMA = "flagquantum-complex64-tf32x3-main78-v1"
PROBE_SHA256 = "3e977f589692555a784aff3b25b24db8d7d72e9517407e124232d13adf817ae9"
FIXTURE_SHA256 = "be932057480138c537f12b3c0bd77c722d26a3d5cc7dcf4b88e51e0ae8ab5025"
CHAIN_SHA256 = {
    "baseline": "999d3db8fd119287a5eaa6e92d03e3d200972f1f9c19d81b1cce45d316e6b998",
    "candidate": "4b5c1b3cb4dddbdd7dcecd5707022fa9140a95a4020071ab785a886901cf8bc4",
}


def load_record(path: Path) -> dict[str, object]:
    found = []
    for line in path.read_text(errors="strict").splitlines():
        if line.startswith("{"):
            found.append(json.loads(line))
    if len(found) != 1:
        raise RuntimeError(f"{path}: expected one JSON record, found {len(found)}")
    return found[0]


def validate(record: dict[str, object], case: str, variant: str) -> None:
    expected = {
        "schema": SCHEMA,
        "fixture_sha256": FIXTURE_SHA256,
        "probe_sha256": PROBE_SHA256,
        "case": case,
        "world": 8,
        "local_world_size": 8,
        "dtype": "torch.complex64",
        "reference_dtype": "torch.complex64",
        "warmups": 8,
        "repetitions": 30,
        "correctness_passed": True,
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise RuntimeError(f"{case}/{variant}: {key}={record.get(key)!r}, expected {value!r}")
    if len(record["iteration_elapsed_us"]) != 30:
        raise RuntimeError(f"{case}/{variant}: expected 30 pooled iterations")
    if record["relative_l2"] > 1e-5 or record["max_abs"] > 1e-5:
        raise RuntimeError(f"{case}/{variant}: correctness threshold exceeded")
    sources = record["planned"]["runtime_sources"]
    if not record["planned"]["runtime_source_all_ranks_match"]:
        raise RuntimeError(f"{case}/{variant}: runtime sources differ across ranks")
    if sources["chain_cut"]["sha256"] != CHAIN_SHA256[variant]:
        raise RuntimeError(f"{case}/{variant}: chain_cut source hash mismatch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    cases: dict[str, object] = {}
    maximum_abs = 0.0
    maximum_relative_l2 = 0.0
    phase_metadata = []
    for variant, tag in PHASES:
        phase_metadata.append({"arm": variant, "tag": tag})

    for case in CASES:
        samples: dict[str, list[float]] = {"baseline": [], "candidate": []}
        phase_medians: dict[str, list[float]] = {"baseline": [], "candidate": []}
        maximum_absolute_error = 0.0
        maximum_relative_error = 0.0
        for variant, tag in PHASES:
            filename = f"{case}_{variant}_{tag}.log"
            record = load_record(args.directory / filename)
            validate(record, case, variant)
            values = [float(item) for item in record["iteration_elapsed_us"]]
            samples[variant].extend(values)
            phase_medians[variant].append(statistics.median(values))
            maximum_absolute_error = max(
                maximum_absolute_error, float(record["max_abs"])
            )
            maximum_relative_error = max(
                maximum_relative_error, float(record["relative_l2"])
            )
        baseline_us = statistics.median(samples["baseline"])
        candidate_us = statistics.median(samples["candidate"])
        speedup = baseline_us / candidate_us
        cases[case] = {
            "baseline_samples": len(samples["baseline"]),
            "candidate_samples": len(samples["candidate"]),
            "baseline_phase_medians_us": phase_medians["baseline"],
            "candidate_phase_medians_us": phase_medians["candidate"],
            "baseline_median_us": baseline_us,
            "candidate_median_us": candidate_us,
            "candidate_speedup": speedup,
            "max_abs": maximum_absolute_error,
            "relative_l2": maximum_relative_error,
        }
        maximum_abs = max(maximum_abs, maximum_absolute_error)
        maximum_relative_l2 = max(maximum_relative_l2, maximum_relative_error)

    speedups = [cases[case]["candidate_speedup"] for case in CASES]
    minimum_case = min(CASES, key=lambda case: cases[case]["candidate_speedup"])
    analysis = {
        "cases": cases,
        "correctness": {
            "maximum_absolute": maximum_abs,
            "maximum_relative_l2": maximum_relative_l2,
        },
        "geomean_candidate_speedup": math.prod(speedups) ** (1.0 / len(speedups)),
        "minimum_case": minimum_case,
        "minimum_speedup": cases[minimum_case]["candidate_speedup"],
        "phase_metadata": phase_metadata,
        "protocol": {
            "aggregation": "pooled iteration maximum-rank median",
            "phase_arms": [variant for variant, _ in PHASES],
            "repetitions_per_phase": 30,
            "samples_per_arm": 90,
            "warmups_per_phase": 8,
        },
        "sources": {
            "baseline": "78d3b76ec489f71717093be1b92f433bbcb23c19",
            "candidate": "be576e411957193340ceb3e4edd43ffc38f07e28",
        },
        "valid": True,
        "world": 8,
    }
    text = json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
