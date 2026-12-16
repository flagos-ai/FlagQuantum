"""Bounded rechecks of a formerly faster width for balanced CUDA placement."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Any

Row = dict[str, Any]


@dataclass(frozen=True)
class Recovery:
    action: str
    width: int
    baseline: float
    slowed: float
    estimated_penalty: float = 0.0
    budget: float = 0.0


def _slowdown(values: list[float]) -> tuple[float, float] | None:
    if len(values) < 6:
        return None
    baseline = median(values[-8:-3])
    if min(values[-3:]) * 10 < 11 * baseline:
        return None
    return baseline, median(values[-3:])


def is_recovery_trial(row: Row) -> bool:
    """Recognize a scheduler recheck without requiring metadata on old receipts."""
    decision = row.get("decision")
    return isinstance(decision, dict) and decision.get("reason") == "recovery_trial"


def recovered_samples(
    rows: list[Row], width: int
) -> tuple[list[float], Recovery | None]:
    """Exclude a confirmed transient episode until it leaves the timing window."""
    matching = [r for r in rows if r["width"] == width]
    values = [r["seconds"] for r in matching]
    for i in range(len(values) - 1, max(-1, len(values) - 6), -1):
        if not is_recovery_trial(matching[i]):
            continue
        change = _slowdown(values[:i])
        if change:
            baseline, slowed = change
            if values[i] <= min(1.08 * baseline, 0.90 * slowed):
                return (values[: i - 3] + values[i:])[-5:], Recovery(
                    "discount", width, baseline, slowed
                )
        break
    return values[-5:], None


def assess_recovery(
    rows: list[Row], active: int, expected_runs: int
) -> Recovery | None:
    """Consider a single alternate launch after three runs on the new width."""
    other = 3 - active
    if len(rows) < 9 or any(r["width"] != active for r in rows[-3:]):
        return None
    if any(is_recovery_trial(r) for r in rows[-8:]):
        return None
    inactive = [r for r in rows if r["width"] == other]
    if any(is_recovery_trial(r) for r in inactive[-3:]):
        return None
    change = _slowdown([r["seconds"] for r in inactive])
    if not change:
        return None
    baseline, slowed = change
    current = median([r["seconds"] for r in rows if r["width"] == active][-5:])
    active_score = current * (1 if active == 1 else 1.25)
    factor = 1 if other == 1 else 1.25
    if baseline * factor >= active_score:
        return None
    penalty = max(0.0, slowed * factor - active_score)
    budget = 0.1 * min(expected_runs, 5) * active_score
    allowed = expected_runs >= 3 and penalty <= budget
    return Recovery(
        "trial" if allowed else "defer", other, baseline, slowed, penalty, budget
    )
