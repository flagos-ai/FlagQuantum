"""Audit all fixed crossover blocks without pooling away slow trials.

Supply one raw directory per block in plan order. A directory may contain
multiple blocks. Worker session numbers are local to each directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import geometric_mean
from typing import Any

from benchmarks.mps_forward_crossover import BURSTS
from benchmarks.mps_forward_crossover_audit import _Checks, audit
from benchmarks.mps_forward_driver_audit import audit as screen
from benchmarks.mps_forward_repeats import CASES, _require


def audit_series(folders: list[Path], qualification: dict[str, Any]) -> dict[str, Any]:
    """Recheck raw tensors and retain failures at their original positions."""
    _require(len(folders) == len(BURSTS), "Expected all crossover blocks in plan order")
    cache: _Checks = {}
    blocks = [
        audit(folder, index, qualification, cache=cache)
        for index, folder in enumerate(folders)
    ]
    cases = []
    for index, case in enumerate(CASES):
        seen: dict[tuple[str, str], int] = {}
        duplicates = []
        missing = []
        slow = []
        ratios = []
        speeds = []
        for b, block in enumerate(blocks):
            row = block["results"][index]
            if not row["paired"]:
                missing.append(b)
                continue
            for arm, digest in row["measured_sha256"].items():
                previous = seen.setdefault((arm, digest), b)
                if previous != b:
                    duplicates.append(dict(arm=arm, first=previous, repeated=b))
            timing = row["timing"]
            if not timing["within_limit"]:
                slow.append(b)
            ratios.append(timing["all_samples"]["ratio"])
            speeds.append(timing["all_samples"]["speedup"])
        valid = not missing and not duplicates
        cases.append(
            dict(
                case=case.name,
                unpaired_blocks=missing,
                repeated_timings=duplicates,
                slow_blocks=slow,
                worst_ratio=max(ratios) if valid else None,
                geomean_speedup=geometric_mean(speeds) if valid else None,
                valid=valid,
            )
        )
    complete = qualification["passed"] and all(r["valid"] for r in cases)
    return dict(
        schema="mps-forward-crossover-series-v1",
        qualification=qualification,
        blocks=blocks,
        cases=cases,
        complete=complete,
        geomean_speedup=geometric_mean(b["geomean_speedup"] for b in blocks)
        if complete
        else None,
        failed_blocks=[b["block"] for b in blocks if not b["block_passed"]],
        series_passed=complete and all(b["block_passed"] for b in blocks),
        release_gate_allowed=False,
        scalability_claim_allowed=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("folders", type=Path, nargs=len(BURSTS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(
        args.output.resolve().is_relative_to(root.resolve())
        for root in [args.screen, *args.folders]
    ):
        parser.error("Keep the report outside capture directories")
    result = audit_series(args.folders, screen(args.screen))
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if not result["series_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
