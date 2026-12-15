"""Compare past placement forecasts with subsequent verified worker timings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from statistics import median
from typing import Any

from flagquantum.runtime._placement_policy import PROBE_SHOTS, Placement, Workload

Receipt = dict[str, Any]


def pair_costs(rows: Sequence[Receipt], plan: Placement) -> list[float]:
    """Prefer costs for the actual reference used in the two-circuit probe."""
    ref = asdict(plan.neighbors[0].workload)
    out = []
    for row in sorted(rows, key=lambda r: r["finished"]):
        pilot = row.get("probe")
        if not isinstance(pilot, dict):
            continue
        t = pilot.get("seconds")
        if (
            pilot.get("status") == "measured"
            and pilot.get("reference") == ref
            and pilot.get("shots_per_basis") == PROBE_SHOTS
            and type(t) in (int, float)
            and 0 < t <= 86400
        ):
            out.append(float(t))
    return out[-5:]


def _forecast(
    row: Receipt, plan: Placement, limits: tuple[int | None, ...]
) -> float | None:
    """Match cold predictions with the same transfer support and correction path."""
    try:
        e = row["economics"]
        if (
            row["single"] != []
            or row["dual"] != []
            or row["assessment"] != "uncertain_transfer"
        ):
            return None
        if e["action"] == "probe":
            width = len(row["probe"]["original_devices"])
        elif e["action"] == "skip_cost":
            width = row["width"]
        else:
            return None
        if width != len(plan.devices) or e["feedback_limits"] != list(limits):
            return None
        refs = row["decision"]["neighbors"]
        if len(refs) != len(plan.neighbors) or any(
            old["workload"] != asdict(new.workload)
            or len(old["sources"]) != len(new.sources)
            for old, new in zip(refs, plan.neighbors, strict=True)
        ):
            return None
        # Phase 43 stored an unadjusted first-launch opportunity.
        gain = e.get("raw_opportunity_per_run", e["opportunity_per_run"])
        if type(gain) in (float, int) and 0 < gain <= 86400:
            return float(gain)
    except (KeyError, TypeError, AttributeError):
        return None
    return None


def gain_ratios(
    rows: Sequence[Receipt], plan: Placement, shots: int, limits: tuple[int | None, ...]
) -> list[float]:
    """One observed-to-predicted opportunity ratio per nearby shot count."""
    groups: dict[int, list[Receipt]] = {}
    for row in sorted(rows, key=lambda r: r["finished"]):
        n = row["profile"]["workflow"]["sparse_shots"]
        if type(n) is int and n != shots and max(n, shots) * 4 <= min(n, shots) * 5:
            groups.setdefault(n, []).append(row)
    ratios = []
    for group in groups.values():
        forecast = None
        times: tuple[list[float], list[float]] = ([], [])
        for row in group:
            if forecast is None:
                forecast = _forecast(row, plan, limits)
                if forecast is None:
                    continue
            times[row["width"] - 1].append(row["seconds"])
        if forecast is None or min(map(len, times)) < 2:
            continue
        a, b = (median(values[-5:]) for values in times)
        observed = (
            (a - b if b <= 0.92 * a else 0.0)
            if len(plan.devices) == 1
            else max(0.0, b - a)
        )
        ratios.append((group[-1]["finished"], min(2.0, observed / forecast)))
    return [ratio for _, ratio in sorted(ratios)[-5:]]


@dataclass(frozen=True)
class Transfer:
    """Support for a bounded adjustment, not a probability estimate."""

    reason: str
    workloads: int = 0
    geometries: int = 0
    weight: float = 0.0
    multiplier: float = 1.0


def transfer_gain(
    target: Workload,
    donors: Mapping[Workload, Sequence[Receipt]],
    plan: Placement,
    shots: int,
    limits: tuple[int | None, ...],
) -> Transfer:
    """Require agreement across independent code geometries for cold jobs."""
    groups: dict[tuple[int, int], list[float]] = {}
    votes = []
    for source, rows in donors.items():
        if source == target or source.workspace_mib != target.workspace_mib:
            continue
        if any(source == ref.workload for ref in plan.neighbors):
            continue
        if any(
            3 * max(a, b) > 4 * min(a, b)
            for a, b in zip(
                (*source.coordinates(), source.volume),
                (*target.coordinates(), target.volume),
                strict=True,
            )
        ):
            continue
        ratios = gain_ratios(rows, plan, shots, limits)
        if ratios:
            vote = median(ratios)
            votes.append(vote)
            groups.setdefault((source.distance, source.rounds), []).append(vote)
    n = len(groups)
    if n < 2:
        return Transfer("insufficient_support", len(votes), n)
    if min(votes) <= 1 <= max(votes) or max(votes) - min(votes) > 0.5:
        return Transfer("disagreement", len(votes), n)
    center = median(median(group) for group in groups.values())
    weight = min(0.25, n / (n + 8))
    return Transfer("applied", len(votes), n, weight, 1 + weight * (center - 1))
