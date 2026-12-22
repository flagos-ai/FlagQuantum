"""Audit strong scaling with independently confirmed placement at each size."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.mps_forward_routing import Row, _identity, _index
from benchmarks.mps_shard_placement import (
    LEVELS,
    validate_block,
    verify_placement_replay,
)
from benchmarks.mps_strong_scaling import (
    _THRESHOLDS,
    CASES,
    _check,
    _verify_frozen_shards,
)

Evidence = tuple[list[Row], bytes, list[Row]]
_DEFAULT = (LEVELS[0], 0)
_TARGETS = frozenset(c.name for c in CASES if c.family == "brickwork")


def _placement_policy(
    row: Row, chosen: Row | None
) -> tuple[tuple[float, int], bool]:
    """Select a layout only when the independent replay confirmed the change.

    A run without placement-plan bindings is a conservative default-layout
    fallback. It is valid after a calibration candidate fails replay, but it
    must not claim that the candidate was calibrated or applied.
    """
    plan_fields = (
        "placement_plan_sha256",
        "requested_cost_floor",
        "placement_calibrated",
    )
    bound = any(key in row for key in plan_fields)
    if chosen is None:
        if row.get("placement_calibrated") is True:
            raise ValueError("Unexpected calibrated placement for the GHZ control")
        return _DEFAULT, bound
    expected = chosen["cost_floor"], chosen["edge_sites"]
    if not bound:
        return _DEFAULT, False
    if row.get("placement_calibrated") is not True:
        raise ValueError("Unbound placement plan for a calibrated circuit")
    if expected != _DEFAULT and not chosen["confirmed"]:
        raise ValueError("Unconfirmed placement change")
    return expected, True


def _confirm(world: int, evidence: Evidence, report: list[Row]) -> None:
    calibration, raw, replay = evidence
    choices = verify_placement_replay(calibration, raw, replay)
    if set(choices) != _TARGETS:
        raise ValueError("Calibrate both brickwork circuits and retain the GHZ control")
    plan = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    trials = _index(calibration, world)
    pairs = _index(replay, world)
    for case, row in zip(CASES, report, strict=True):
        item = choices.get(case.name)
        expected, bound = _placement_policy(row, item)
        if bound and (
            row.get("placement_plan_sha256") != digest
            or row.get("placement_calibrated") is not (item is not None)
            or row.get("requested_cost_floor") != LEVELS[0]
            or _identity(row) != plan["identities"]
        ):
            raise ValueError("Unbound placement plan or device order")
        if not bound and any(
            key in row
            for key in ("placement_plan_sha256", "requested_cost_floor")
        ):
            raise ValueError("Partial placement-plan binding")
        if item is not None:
            trial = trials[case.name]["series"]
            blocks = pairs[case.name]["paired"]
            if any(row["samples_ms"] == x["samples_ms"] for x in [*trial, *blocks]):
                raise ValueError("Scaling run must use fresh timings")
            if len(row["samples_ms"]) != len(blocks[0]["samples_ms"]):
                raise ValueError("Changed measurement count")
        validate_block(row, case.name, row, plan, *expected)


def audit(
    reports: list[list[Row]], evidence: list[Evidence], *, partial: bool = False
) -> list[Row]:
    """Use the original one-rank result for every ratio and accuracy comparison."""
    sizes = (2, 3) if partial else (4, 5)
    if (
        len(reports) not in sizes
        or len(evidence) != len(reports) - 2
        or any(len(group) != len(CASES) for group in reports)
    ):
        raise ValueError(
            "Expected consecutive rank counts, all controls and one calibration per size from four ranks"
        )
    output = []
    for index, report in enumerate(reports):
        world = 2**index
        if world >= 4:
            _confirm(world, evidence[index - 2], report)
        for case, row, base in zip(CASES, report, reports[0], strict=True):
            if not row.get("cuquantum_mps") or "paired" in row or "series" in row:
                raise ValueError(
                    "Expected a separate run with direct cuQuantum validation"
                )
            if world <= 2 and (
                (row["cost_floor"], row["edge_sites"]) != _DEFAULT
                or any(
                    key in row
                    for key in (
                        "placement_plan_sha256",
                        "requested_cost_floor",
                        "placement_calibrated",
                    )
                )
            ):
                raise ValueError("Use the default cuts at one and two ranks")
            # Only the two independently validated placement parameters may
            # differ. Keep the single-rank numerical reference and time intact.
            reference = dict(
                base, cost_floor=row["cost_floor"], edge_sites=row["edge_sites"]
            )
            _check(row, case, world, reference)
            speedup = base["median_ms"] / row["median_ms"]
            efficiency = speedup / world
            target = _THRESHOLDS.get(world)
            output.append(
                dict(
                    row,
                    baseline_ms=base["median_ms"],
                    speedup=speedup,
                    efficiency=efficiency,
                    efficiency_target=target,
                    target_met=None if target is None else efficiency >= target,
                    scaling="calibrated_strong",
                    partial=partial,
                )
            )
    _verify_frozen_shards(reports)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument(
        "--evidence",
        nargs=3,
        action="append",
        type=Path,
        default=[],
        metavar=("CALIBRATION", "PLAN", "REPLAY"),
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Diagnostics ending at 2 or 4 ranks only.",
    )
    args = parser.parse_args()
    rows = audit(
        [json.loads(p.read_bytes()) for p in args.reports],
        [
            (json.loads(c.read_bytes()), p.read_bytes(), json.loads(r.read_bytes()))
            for c, p, r in args.evidence
        ],
        partial=args.partial,
    )
    print(json.dumps(rows, indent=2, allow_nan=False))
    if any(r["target_met"] is False for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
